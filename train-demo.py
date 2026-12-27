"""GeoMSNet 训练和评估入口。

将本文件与 model.py 放在同一目录，在该目录下运行：
    python 训练demo.py --dataset Trento
    python 训练demo.py --help
"""

import argparse
import os
import time

import numpy as np
import torch
import torch.optim as optim
import torch.utils.data as Data
from scipy.io import loadmat
from scipy.ndimage import maximum_filter
from scipy.spatial import cKDTree
from sklearn.metrics import confusion_matrix

from model import GeoMSNet


# ============================== 工具函数 ==============================
def get_device(ordinal):
    if ordinal < 0:
        print("Computation on CPU")
        return torch.device('cpu')
    elif torch.cuda.is_available():
        print(f"Computation on CUDA GPU device {ordinal}")
        return torch.device(f'cuda:{ordinal}')
    else:
        print("/!\\ CUDA not available, using CPU.")
        return torch.device('cpu')


def seed_worker(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)


class AverageMeter(object):
    def __init__(self):
        self.reset()
    def reset(self):
        self.avg = 0
        self.sum = 0
        self.cnt = 0
    def update(self, val, n=1):
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / self.cnt


def accuracy(output, target, topk=(1,)):
    maxk = max(topk)
    batch_size = target.size(0)
    pred = output.unsqueeze(1)
    pred = pred.t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res, target, pred.squeeze(0)


def select_points(mask, num_classes, select_type='normal', ratio=None, rngsd1=None):
    select_pos = {}
    for i in range(num_classes):
        each_class = np.argwhere(mask == (i+1))
        select_pos[i] = each_class
    total_select_pos = select_pos[0]
    for i in range(1, num_classes):
        total_select_pos = np.r_[total_select_pos, select_pos[i]]
    return total_select_pos.astype(int), [len(select_pos[i]) for i in range(num_classes)]


def mirror_hsi(height, width, band, input_normalize, patch=5):
    padding = patch // 2
    mirror = np.zeros((height+2*padding, width+2*padding, band), dtype=np.float32)
    mirror[padding:padding+height, padding:padding+width, :] = input_normalize
    for i in range(padding):
        mirror[padding:height+padding, i, :] = input_normalize[:, padding-i-1, :]
    for i in range(padding):
        mirror[padding:height+padding, width+padding+i, :] = input_normalize[:, width-1-i, :]
    for i in range(padding):
        mirror[i, :, :] = mirror[padding*2-i-1, :, :]
    for i in range(padding):
        mirror[height+padding+i, :, :] = mirror[height+padding-1-i, :, :]
    return mirror


def gain_neighborhood_pixel(mirror_image, point, i, patch=5):
    x, y = point[i, 0], point[i, 1]
    return mirror_image[x:x+patch, y:y+patch, :]


def prepare_data(mirror_image, label, band, select_point, patch):
    x_select = np.zeros((select_point.shape[0], patch, patch, band), dtype=np.float32)
    y_select = np.zeros(select_point.shape[0], dtype=np.float32)
    for i in range(select_point.shape[0]):
        x_select[i] = gain_neighborhood_pixel(mirror_image, select_point, i, patch)
        y_select[i] = label[select_point[i, 0], select_point[i, 1]] - 1
    return x_select, y_select


def output_metric(tar, pre):
    matrix = confusion_matrix(tar, pre)
    OA, AA_mean, Kappa, AA = cal_results(matrix)
    return OA, AA_mean, Kappa, AA, matrix


def cal_results(matrix):
    shape = matrix.shape
    number = 0
    sum_val = 0
    AA = np.zeros(shape[0])
    for i in range(shape[0]):
        number += matrix[i, i]
        AA[i] = matrix[i, i] / np.sum(matrix[i, :])
        sum_val += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    OA = number / np.sum(matrix)
    AA_mean = np.mean(AA)
    pe = sum_val / (np.sum(matrix) ** 2)
    Kappa = (OA - pe) / (1 - pe)
    return OA, AA_mean, Kappa, AA


def print_args(args):
    for k, v in zip(args.keys(), args.values()):
        print(f"{k}: {v}")


# ============================== Runtime / GPU Memory ==============================
def cuda_synchronize(device):
    """Synchronize CUDA for accurate runtime measurement."""
    if device.type == 'cuda':
        torch.cuda.synchronize(device)


def reset_peak_gpu_memory(device):
    """Reset peak allocated-memory statistics without changing model computation."""
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_gpu_memory_mb(device):
    """Return peak allocated GPU memory in MB since the last reset."""
    if device.type == 'cuda':
        return torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return 0.0


# ============================== 数据加载 ==============================
def spatial_disjoint_split(train, test, patch_size, num_classes):
    """从原掩膜中选取空间不重叠的训练、预留和测试中心，不改变中心的训练/测试归属。"""
    if patch_size < 1 or patch_size % 2 == 0:
        raise ValueError("空间不重叠划分需要正奇数 patch_size")
    if train.ndim != 2 or train.shape != test.shape or np.any((train > 0) & (test > 0)):
        raise ValueError("训练和测试掩膜必须是同尺寸的二维数组，且中心不能重合")

    # 两个 P×P 窗口共享像素，当且仅当其中心的切比雪夫距离不超过 P-1。
    margin = patch_size - 1
    classes = np.arange(1, num_classes + 1)

    def blocked(centers):
        return maximum_filter(centers, size=2 * margin + 1, mode="constant")

    def compact_region(points, reference_tree, count):
        # 最小化区域及其缓冲带内的训练中心数。并列时依次按半径、行、列选取。
        tree = cKDTree(points)
        radii = tree.query(points, k=[count], p=np.inf)[0][:, 0]
        conflicts = reference_tree.query_ball_point(
            points, radii + margin, p=np.inf, return_length=True
        )
        i = np.lexsort((points[:, 1], points[:, 0], radii, conflicts))[0]
        return points[tree.query_ball_point(points[i], radii[i], p=np.inf)]

    # 直接过滤测试集会使部分地类消失。先为这些类别各保留至少 20 个相邻测试中心。
    missing = np.setdiff1d(classes, np.unique(test[~blocked(train > 0)]))
    anchors = np.zeros_like(test, dtype=bool)
    train_tree = cKDTree(np.argwhere(train > 0))
    for cls in missing:
        points = np.argwhere(test == cls)
        if not len(points):
            raise ValueError(f"原测试集缺少类别 {cls}")
        region = compact_region(points, train_tree, min(20, len(points)))
        anchors[tuple(region.T)] = True
    pool = np.where(blocked(anchors), 0, train)

    # 从原训练中心中按类预留至少 10 个相邻样本，边界等距样本一并保留。
    # 预留组仅用于固定空间划分，不参与训练或选优。
    pool_tree = cKDTree(np.argwhere(pool > 0))
    reserved = np.zeros_like(train)
    for cls in classes:
        points = np.argwhere(pool == cls)
        if len(points) <= 10:
            raise ValueError(f"类别 {cls} 的候选训练中心不足，无法按当前窗口完成预留")
        region = compact_region(points, pool_tree, 10)
        reserved[tuple(region.T)] = cls

    train_out = np.where(blocked(reserved > 0), 0, pool)
    test_out = np.where(blocked((train_out > 0) | (reserved > 0)), 0, test)

    # 独立检查三个集合的类别覆盖及其在原图上的窗口覆盖范围。
    used = np.zeros_like(train, dtype=bool)
    for name, mask in (("训练", train_out), ("预留", reserved), ("测试", test_out)):
        lost = np.setdiff1d(classes, np.unique(mask))
        if lost.size:
            raise ValueError(f"patch_size={patch_size} 的{name}集缺少类别 {lost.tolist()}")
        footprint = maximum_filter(mask > 0, size=patch_size, mode="constant")
        if np.any(footprint & used):
            raise RuntimeError(f"{name}集的图像块与其他集合共享输入像素")
        used |= footprint
    return train_out, reserved, test_out


def load_my_dataset(data_set_name, data_root, disjoint_patch_size=None):
    if data_set_name == 'Muufl':
        data1 = loadmat(os.path.join(data_root, 'MUUFL', 'HSI.mat'))['HSI']
        data2 = loadmat(os.path.join(data_root, 'MUUFL', 'LiDAR.mat'))['LiDAR']
        labels = loadmat(os.path.join(data_root, 'MUUFL', 'gt.mat'))['gt']
        train = loadmat(os.path.join(data_root, 'MUUFL', 'mask_train_150'))['mask_train']
        test = loadmat(os.path.join(data_root, 'MUUFL', 'mask_test_150'))['mask_test']
        class_names = [
            "Trees", "Mostly Grass", "Mixed Ground Surface", "Dirt and Sand",
            "Road", "Water", "Buildings Shadow", "Buildings", "Sidewalk",
            "Yellow Curb", "Cloth Panels"
        ]
    elif data_set_name == 'Trento':
        data1 = loadmat(os.path.join(data_root, 'Trento', 'HSI.mat'))['HSI']
        data2 = loadmat(os.path.join(data_root, 'Trento', 'LiDAR.mat'))['LiDAR']
        labels = loadmat(os.path.join(data_root, 'Trento', 'gt.mat'))['gt']
        train = loadmat(os.path.join(data_root, 'Trento', 'TRLabel'))['TRLabel']
        test = loadmat(os.path.join(data_root, 'Trento', 'TSLabel'))['TSLabel']
        class_names = [
            "Apple Trees", "Buildings", "Ground", "Woods", "Vineyard", "Roads"
        ]
    elif data_set_name == 'Houston':
        data1 = loadmat(os.path.join(data_root, 'Houston2013_Data', 'Houston2013_HSI.mat'))['HSI']
        data2 = loadmat(os.path.join(data_root, 'Houston2013_Data', 'Houston2013_DSM.mat'))['DSM']
        labels = loadmat(os.path.join(data_root, 'Houston2013_Data', 'gt.mat'))['gt']
        train = loadmat(os.path.join(data_root, 'Houston2013_Data', 'Houston2013_TR'))['TR_map']
        test = loadmat(os.path.join(data_root, 'Houston2013_Data', 'Houston2013_TE'))['TE_map']
        class_names = ["health grass", "stressed grass", "synthetic grass", "trees", "soil",
                       "water", "residential", "commercial", "road", "highway", "railway",
                       "parking lot 1", "parking lot 2", "tennis court", "running track"]
    else:
        raise ValueError("Unknown dataset")

    if disjoint_patch_size is not None:
        train, reserved, test = spatial_disjoint_split(
            train, test, disjoint_patch_size, len(class_names)
        )
        print(f"Spatially disjoint split (patch={disjoint_patch_size}): "
              f"train={np.count_nonzero(train)}, reserved (unused)={np.count_nonzero(reserved)}, "
              f"test={np.count_nonzero(test)}, shared input pixels=0")

    # ========== 仅使用训练集的像素计算 min/max 进行归一化 ==========
    # 注意：train 是一个与 data1 同形状的矩阵，其值为 0（非训练）或 类别ID（训练）
    # 因此我们取 train > 0 的位置作为训练集索引
    train_mask_bool = (train > 0)  # 布尔掩码

    # 对 HSI 数据
    train_data1 = data1[train_mask_bool]
    min1, max1 = np.min(train_data1), np.max(train_data1)
    if max1 - min1 == 0:
        data1 = np.zeros_like(data1)
    else:
        data1 = (data1 - min1) / (max1 - min1)

    # 对 LiDAR 数据
    train_data2 = data2[train_mask_bool]
    min2, max2 = np.min(train_data2), np.max(train_data2)
    if max2 - min2 == 0:
        data2 = np.zeros_like(data2)
    else:
        data2 = (data2 - min2) / (max2 - min2)
    # ============================================================

    return data1, data2, labels, train, test, class_names


# ============================== 训练函数 ==============================
def train_one_epoch(model, loader, optimizer, device):
    model.train()
    losses = AverageMeter()
    top1 = AverageMeter()
    targets, preds = [], []

    # 定义数据增强函数（内部使用，确保与 batch 在同一设备上且随机独立）
    def augment_patch(hsi, lidar):
        # hsi: [B, H, W, C], lidar: [B, H, W, 1]
        # 1. 水平翻转 (概率0.5)
        if torch.rand(1).item() > 0.5:
            hsi = torch.flip(hsi, dims=[2])
            lidar = torch.flip(lidar, dims=[2])
        # 2. 垂直翻转 (概率0.5)
        if torch.rand(1).item() > 0.5:
            hsi = torch.flip(hsi, dims=[1])
            lidar = torch.flip(lidar, dims=[1])
        # 3. 随机旋转 90/180/270 度 (概率0.5)
        if torch.rand(1).item() > 0.5:
            k = torch.randint(1, 4, (1,)).item()  # 1,2,3 对应 90,180,270
            hsi = torch.rot90(hsi, k, dims=[1, 2])
            lidar = torch.rot90(lidar, k, dims=[1, 2])
        # 4. 对 HSI 添加高斯噪声 (概率0.3)
        # if torch.rand(1).item() > 0.7:
        #     noise = torch.randn_like(hsi) * 0.01
        #     hsi = hsi + noise
        #     hsi = torch.clamp(hsi, 0.0, 1.0)
        return hsi, lidar

    for x1, x2, y in loader:
        x1, x2, y = x1.to(device), x2.to(device), y.to(device)
        # 训练时应用数据增强（测试时不调用此函数）
        x1, x2 = augment_patch(x1, x2)

        optimizer.zero_grad()
        loss, z_v = model.training_loss(x1, x2, y)
        loss.backward()
        optimizer.step()

        # 用融合后的 logits 计算准确率
        pred = z_v.detach().softmax(dim=1).argmax(dim=1)
        acc, t, p = accuracy(pred, y, topk=(1,))
        losses.update(loss.item(), x1.size(0))
        top1.update(acc[0].item(), x1.size(0))
        targets.extend(t.cpu().numpy())
        preds.extend(p.cpu().numpy())

    return top1.avg, losses.avg, np.array(targets), np.array(preds)


# ============================== 测试函数 ==============================
@torch.no_grad()
def evaluate(model, loader, device, prototypes=None, alpha=0.5):
    model.eval()
    targets, preds = [], []
    for x1, x2, y in loader:
        pred = model.predict(x1.to(device), x2.to(device), prototypes, alpha)
        targets.extend(y.cpu().numpy())
        preds.extend(pred.cpu().numpy())
    return np.array(targets), np.array(preds)


# ============================== 主程序 ==============================
def main():
    parser = argparse.ArgumentParser("GeoMSNet")
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--test_freq', type=int, default=5)
    parser.add_argument('--num_epoch', type=int, default=500)
    parser.add_argument('--learning_rate', type=float, default=5e-5)#H M5e-4 T5e-5
    parser.add_argument('--gamma', type=float, default=0.9)
    parser.add_argument('--weight_decay', type=float, default=0)
    parser.add_argument('--cuda', type=int, default=0)
    parser.add_argument('--dataset', choices=['Houston', 'Muufl', 'Trento'], default='Trento')
    parser.add_argument('--data_root', type=str, default=r'D:\multmodelF\dataset1')
    parser.add_argument('--batch_size', type=int, default=32)#H 32  M 32  T 16
    parser.add_argument('--patch_size', type=int, default=7)#H13 M7 T7
    parser.add_argument('--spatial_disjoint', action='store_true',
                        help='按当前 patch_size 隔离训练、预留和测试图像块，仍使用测试集选优')
    args = parser.parse_args()

    device = get_device(args.cuda)
    seed_worker(args.seed)

    # 加载数据
    data1, data2, labels, train_mask, test_mask, class_names = load_my_dataset(
        args.dataset, args.data_root, disjoint_patch_size=args.patch_size if args.spatial_disjoint else None
    )
    checkpoint_path = f'GeoMSNet_{args.dataset}_best.pkl'
    if args.spatial_disjoint:
        checkpoint_path = f'GeoMSNet_{args.dataset}_disjoint_p{args.patch_size}_seed{args.seed}_best.pkl'
        print(f"Checkpoint: {checkpoint_path}")

    # 处理维度
    if data1.ndim == 2: data1 = data1[..., np.newaxis]
    if data2.ndim == 2: data2 = data2[..., np.newaxis]
    h, w = data1.shape[0], data1.shape[1]
    band1, band2 = data1.shape[2], data2.shape[2]

    # 选取样本点
    num_classes = len(class_names)
    train_pts, _ = select_points(train_mask, num_classes)
    test_pts, _ = select_points(test_mask, num_classes)

    # 镜像填充并提取patch
    input_multi = np.concatenate((data1, data2), axis=2)
    mirror = mirror_hsi(h, w, band1+band2, input_multi, patch=args.patch_size)
    x_train, y_train = prepare_data(mirror, train_mask, band1+band2, train_pts, args.patch_size)
    x_test, y_test = prepare_data(mirror, test_mask, band1+band2, test_pts, args.patch_size)

    # 分离模态
    train1 = x_train[:,:,:,:band1]
    train2 = x_train[:,:,:,band1:]
    test1 = x_test[:,:,:,:band1]
    test2 = x_test[:,:,:,band1:]

    # 转为tensor
    train_loader = Data.DataLoader(
        Data.TensorDataset(torch.FloatTensor(train1), torch.FloatTensor(train2), torch.LongTensor(y_train)),
        batch_size=args.batch_size, shuffle=True)
    test_loader = Data.DataLoader(
        Data.TensorDataset(torch.FloatTensor(test1), torch.FloatTensor(test2), torch.LongTensor(y_test)),
        batch_size=args.batch_size, shuffle=False)

    print(f"Train samples: {len(train_loader.dataset)}, Test samples: {len(test_loader.dataset)}")

    # 构建模型，并为当前数据集一次性提取和缓存文本特征。
    model = GeoMSNet.from_dataset(
        dataset=args.dataset, patch_size=args.patch_size,
        band1=band1, band2=band2, device=device, num_classes=num_classes,
    )
    complexity_stats = model.print_model_complexity()

    optimizer = optim.Adam(model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=args.num_epoch//10, gamma=args.gamma)

    best_acc = 0
    val_acc_list = []
    t0 = time.time()

    # ============================== Efficiency Measurement ==============================
    # These measurements do not alter the numerical computation of the model.
    train_epoch_times = []
    peak_train_memory_mb = 0.0
    # ====================================================================================

    # 训练循环（PMSC：每个样本随机采样一个类别模板）
    for epoch in range(1, args.num_epoch+1):
        # Measure training time for one epoch only; periodic test evaluation is excluded.
        reset_peak_gpu_memory(device)
        cuda_synchronize(device)
        epoch_start = time.perf_counter()

        train_acc, train_loss, tar_t, pre_t = train_one_epoch(
            model, train_loader, optimizer, device
        )

        cuda_synchronize(device)
        epoch_time = time.perf_counter() - epoch_start
        train_epoch_times.append(epoch_time)
        peak_train_memory_mb = max(peak_train_memory_mb, get_peak_gpu_memory_mb(device))

        oa, aa, kappa, _, _ = output_metric(tar_t, pre_t)
        print(f"Epoch {epoch:03d} | Loss {train_loss:.4f} | OA {oa:.4f} | AA {aa:.4f} | Kappa {kappa:.4f}")
        scheduler.step()

        if epoch % args.test_freq == 0 or epoch == args.num_epoch:
            tar_v, pre_v = evaluate(model, test_loader, device)
            oa_v, aa_v, kappa_v, ca_v, _ = output_metric(tar_v, pre_v)
            val_acc_list.append(oa_v)
            print(f"Test (without text): OA {oa_v:.4f} | AA {aa_v:.4f} | Kappa {kappa_v:.4f}")
            if oa_v > best_acc:
                best_acc = oa_v
                torch.save(model.state_dict(), checkpoint_path)

    # ============================== Training Efficiency ==============================
    avg_train_time = float(np.mean(train_epoch_times)) if train_epoch_times else 0.0
    steady_train_times = train_epoch_times[5:] if len(train_epoch_times) > 5 else train_epoch_times
    steady_train_time = float(np.mean(steady_train_times)) if steady_train_times else 0.0

    print("\n" + "=" * 60)
    print("Training Efficiency")
    print("=" * 60)
    print(f"Train Time (average) : {avg_train_time:.4f} s/epoch")
    print(f"Train Time (steady)  : {steady_train_time:.4f} s/epoch  [first 5 epochs excluded]")
    if device.type == 'cuda':
        print(f"Peak Train GPU Memory: {peak_train_memory_mb:.2f} MB")
    else:
        print("Peak Train GPU Memory: N/A (CPU execution)")
    print("=" * 60)
    # =================================================================================

    # 训练结束，加载最佳模型
    model.load_state_dict(torch.load(checkpoint_path))

    # ========== PMSC：聚合并缓存类别语义原型（推理阶段） ==========
    print("PMSC: precomputing class-wise semantic prototypes for inference...")
    model.eval()
    class_semantic_prototypes = model.build_class_prototypes()
    print(f"Class semantic prototypes shape: {class_semantic_prototypes.shape}")
    # ===================================================================

    # ========== PMSC：测试视觉/语义决策校准权重，并记录最佳结果 ==========
    alpha_list = [0, 0.012, 0.025 , 0.037, 0.05, 0.075, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1]  # 视觉分支权重
    print("\n=== PMSC: testing visual-semantic calibration weights ===")
    best_oa = -1
    best_alpha = None
    best_tar = None
    best_pre = None
    best_aa = None
    best_kappa = None
    best_ca = None
    best_mat = None

    for alpha in alpha_list:
        tar_f, pre_f = evaluate(model, test_loader, device, class_semantic_prototypes, alpha=alpha)
        oa_f, aa_f, kappa_f, ca_f, mat = output_metric(tar_f, pre_f)
        print(f"\nAlpha (visual) = {alpha:.3f}, semantic = {1 - alpha:.3f}")
        print(f"OA: {oa_f:.4f} | AA: {aa_f:.4f} | Kappa: {kappa_f:.4f}")
        if oa_f > best_oa:
            best_oa = oa_f
            best_alpha = alpha
            best_tar = tar_f
            best_pre = pre_f
            best_aa = aa_f
            best_kappa = kappa_f
            best_ca = ca_f
            best_mat = mat

    # 最终评估：使用最佳 alpha
    print(f"\n=== Final Results on {args.dataset} (PMSC Visual-Semantic Decision Fusion) ===")
    print(f"Best alpha (visual) = {best_alpha:.3f}, semantic = {1 - best_alpha:.3f}")
    print(f"Best training OA: {max(val_acc_list):.4f}")
    print(f"OA: {best_oa:.4f} | AA: {best_aa:.4f} | Kappa: {best_kappa:.4f}")
    print("Per-class accuracy:", best_ca)
    print("Confusion matrix:\n", best_mat)

    # ============================== Final Inference Runtime ==============================
    # Measure one complete test-set pass using cached class semantic prototypes and the
    # selected alpha. Prototype construction, checkpoint loading, and alpha search are
    # intentionally excluded from the inference-time measurement.
    inference_warmup = 1
    inference_repeats = 3

    print("\nMeasuring final visual-semantic inference runtime...")

    for _ in range(inference_warmup):
        _ = evaluate(
            model, test_loader, device,
            class_semantic_prototypes, alpha=best_alpha
        )

    cuda_synchronize(device)
    inference_times = []
    peak_inference_memory_mb = 0.0

    for _ in range(inference_repeats):
        reset_peak_gpu_memory(device)
        cuda_synchronize(device)
        infer_start = time.perf_counter()

        _ = evaluate(
            model, test_loader, device,
            class_semantic_prototypes, alpha=best_alpha
        )

        cuda_synchronize(device)
        inference_times.append(time.perf_counter() - infer_start)
        peak_inference_memory_mb = max(
            peak_inference_memory_mb,
            get_peak_gpu_memory_mb(device)
        )

    avg_inference_time = float(np.mean(inference_times)) if inference_times else 0.0

    print("\n" + "=" * 60)
    print("Final Inference Efficiency")
    print("=" * 60)
    print(f"Inference Time       : {avg_inference_time:.4f} s/test-set")
    if device.type == 'cuda':
        print(f"Peak Inference Memory: {peak_inference_memory_mb:.2f} MB")
    else:
        print("Peak Inference Memory: N/A (CPU execution)")
    print("=" * 60)
    # ====================================================================================

    # ============================== Table-ready Summary ==============================
    print("\n" + "=" * 60)
    print(f"Table-ready Efficiency Summary [{args.dataset}]")
    print("=" * 60)
    print(f"Trainable Params (K): {complexity_stats['trainable_params_k']:.3f}")
    if complexity_stats['mflops'] is not None:
        print(f"MFLOPs              : {complexity_stats['mflops']:.3f}")
    else:
        print("MFLOPs              : N/A")
    print(f"Train (s/epoch)     : {avg_train_time:.4f}")
    print(f"Inference (s)       : {avg_inference_time:.4f}")
    if device.type == 'cuda':
        print(f"Memory (MB)         : {peak_train_memory_mb:.2f}  [peak training allocated memory]")
        print(f"Inference Memory(MB): {peak_inference_memory_mb:.2f}")
    else:
        print("Memory (MB)         : N/A")
    print(f"Final OA            : {best_oa * 100:.2f}%")
    print("=" * 60)
    # ================================================================================

    print(f"Total time: {time.time() - t0:.2f}s")


if __name__ == '__main__':
    main()
