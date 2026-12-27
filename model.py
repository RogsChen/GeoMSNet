"""GeoMSNet 的完整模型实现，输入为 [B, H, W, C] 格式的 HSI 和 LiDAR 图像块。

仅做视觉推理时可直接构建 GeoMSNet(patch_size, band1, band2, num_classes)，
加载 state_dict 后调用 net.eval() 和 net.predict(hsi, lidar)。

训练与视觉语义融合示例（输入张量与网络放在同一设备上）：
    net = GeoMSNet.from_dataset("Trento", patch_size=7, band1=63, band2=1, device="cuda")
    net.train()
    loss, logits = net.training_loss(hsi, lidar, labels)
    loss.backward()
    net.eval()
    prototypes = net.build_class_prototypes()
    predictions = net.predict(hsi, lidar, prototypes, alpha=0.5)
"""

import math
from copy import deepcopy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from mamba_ssm import Mamba
from scipy.optimize import linear_sum_assignment


@torch.no_grad()
def precompute_clip_templates(templates, device):
    """一次提取当前数据集的 CLIP 上下文特征 [C,M,77,512] 和 EOT 位置 [C,M]。"""
    import clip

    if not templates or not templates[0] or any(len(t) != len(templates[0]) for t in templates):
        raise ValueError("每个类别需要相同数量的非空文本模板")

    tokens = clip.tokenize([prompt for group in templates for prompt in group]).to(device)
    # CLIP 仅用于预提取，不进入 GeoMSNet 的优化器或检查点。
    clip_model, _ = clip.load("ViT-B/32", device=device, jit=False)
    clip_model.eval().requires_grad_(False)
    # 与 OpenAI CLIP 的 encode_text 一致，保留 EOT 池化前的整个序列。
    x = clip_model.token_embedding(tokens).type(clip_model.dtype)
    x = x + clip_model.positional_embedding.type(clip_model.dtype)
    x = clip_model.transformer(x.permute(1, 0, 2)).permute(1, 0, 2)
    x = clip_model.ln_final(x).float().contiguous()
    shape = (len(templates), len(templates[0]))
    return x.view(*shape, *x.shape[1:]), tokens.argmax(dim=-1).view(*shape)


def standardize_logits(z, eps=1e-6):
    """每个样本沿类别维标准化，使用总体标准差，常数分数向量映射为零。"""
    std, mean = torch.std_mean(z, dim=1, unbiased=False, keepdim=True)
    return (z - mean) / std.clamp_min(eps)


def cal_similarity(image, text, sigma=10):
    """按批次内的响应计算高斯相似度，行对应文本维度，列对应视觉维度。"""
    distance = torch.norm(image.unsqueeze(1) - text.unsqueeze(2), dim=0)
    return torch.exp(-distance**2 / (2 * sigma**2))


# ============================== 模型组件 ==============================
class LayerNorm(nn.LayerNorm):
    def forward(self, x):
        return super().forward(x.float()).type(x.dtype)


class HSIEncoder(nn.Module):
    def __init__(self, in_bands, pca_dim=64, out_channels=64):
        super().__init__()
        self.spectral_projection = nn.Conv2d(in_bands, pca_dim, kernel_size=1)
        self.conv3d = nn.Sequential(
            nn.Conv3d(1, 4, (3,3,3), padding=(1,1,1)),
            nn.BatchNorm3d(4),
            nn.GELU(),
        )
        self.conv2d = nn.Sequential(
            nn.Conv2d(4 * pca_dim, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.GELU(),
            # nn.Dropout2d(0.1),
        )
    def forward(self, x):
        x = self.spectral_projection(x)
        b, c, h, w = x.shape
        x = x.view(b, 1, c, h, w)
        x = self.conv3d(x)
        x = x.view(b, -1, h, w)
        return self.conv2d(x)


class LiDAREncoder(nn.Module):
    def __init__(self, in_bands, out_channels=64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_bands, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.Conv2d(32, out_channels, 3, padding=1), nn.BatchNorm2d(out_channels),nn.GELU(),
            # nn.Dropout2d(0.1),
        )
    def forward(self, x):
        return self.net(x)


class ModalitySpecificFeatureExtractor(nn.Module):
    def __init__(self, band1, band2, embed_dim):
        super().__init__()
        self.hsi = HSIEncoder(band1, pca_dim=64, out_channels=64)
        self.lidar = LiDAREncoder(band2, out_channels=64)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(64, embed_dim, 1)
        self.fc2 = nn.Conv2d(64, embed_dim, 1)

    def forward(self, x1, x2):
        out1 = self.hsi(x1)
        out2 = self.lidar(x2)
        # 保留批次维，末批仅有一个样本时仍输出 [1, d]。
        feat1 = self.fc1(self.gap(out1)).flatten(1)
        feat2 = self.fc2(self.gap(out2)).flatten(1)
        return out1, out2, feat1, feat2


class PMSCTextEncoder(nn.Module):
    def __init__(self, embed_dim, clip_width, transformer_width):
        super().__init__()
        self.input_projection = nn.Linear(clip_width, transformer_width)
        self.mamba = Mamba(d_model=transformer_width, d_state=16, d_conv=4, expand=2)
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(torch.empty(transformer_width, embed_dim))
        nn.init.normal_(self.text_projection, std=transformer_width**-0.5)

    def forward(self, clip_features, eot):
        # CLIP 已包含位置信息。投影和 Mamba 参与训练，缓存中只保存冻结特征。
        projected = self.input_projection(clip_features)  # [B,77,64]
        x = self.ln_final(projected + self.mamba(projected))
        sentence = x[torch.arange(x.size(0), device=x.device), eot] @ self.text_projection
        # 重构目标分支停止梯度，两个解码器仍输出 [B,77,64]。
        return sentence, projected.detach()


class PMSCTextDecoder(nn.Module):
    def __init__(self, embed_dim, context_length, transformer_width):
        super().__init__()
        self.decoder = nn.Linear(embed_dim, context_length * transformer_width)
        self.mamba = Mamba(d_model=transformer_width, d_state=16, d_conv=4, expand=2)

    def forward(self, z):
        x = self.decoder(z)
        x = x.view(x.size(0), -1, self.mamba.d_model)
        return self.mamba(x)


class CNN_Classifier(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(64, 32, 1), nn.BatchNorm2d(32), nn.LeakyReLU(), nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(32, num_classes, 1))
    def forward(self, x):
        return self.conv(x).squeeze(-1).squeeze(-1)


class MRISFusionModule(nn.Module):
    """
    将两个 [B,C,H,W] 特征在空间序列维度按位置交错：
    [hsi1,lid1,hsi2,lid2,...] -> Mamba -> 拆回两段并逐位置融合 -> [B,C,H,W]
    """

    def __init__(self, embed_dim=64, fuse="weighted"):
        super().__init__()
        self.mamba = Mamba(d_model=embed_dim, d_state=16, d_conv=4, expand=2)
        self.norm_pre = nn.LayerNorm(embed_dim)
        self.norm_post = nn.LayerNorm(embed_dim)
        # self.pos_encoder = nn.Parameter(torch.randn(1, 338, embed_dim) * 0.02)  # 338 = 2*13*13
        self.ffn = nn.Sequential(
            nn.Linear(embed_dim, embed_dim * 4),
            nn.GELU(),
            nn.Linear(embed_dim * 4, embed_dim),
            nn.Dropout(0.1),
        )
        assert fuse in ["mean", "sum", "hsi", "lidar", "weighted"]
        self.fuse = fuse

        # 可学习的加权平均参数
        if self.fuse == "weighted":
            self.alpha = nn.Parameter(torch.tensor(0.5))  # HSI权重

    @staticmethod
    def _to_seq(x):
        # [B,C,H,W] -> [B,N,C]
        B, C, H, W = x.shape
        return x.view(B, C, H * W).permute(0, 2, 1), H, W

    @staticmethod
    def _to_map(seq, H, W):
        # [B,N,C] -> [B,C,H,W]
        B, N, C = seq.shape
        return seq.permute(0, 2, 1).view(B, C, H, W)

    @staticmethod
    def _interleave(a, b):
        # a,b: [B,N,C] -> interleaved: [B,2N,C]
        B, N, C = a.shape
        cat = torch.stack([a, b], dim=2).reshape(B, 2 * N, C)
        return cat

    @staticmethod
    def _deinterleave(x):
        # x: [B,2N,C] -> a,b: [B,N,C]（奇偶拆分）
        B, twoN, C = x.shape
        N = twoN // 2
        y = x.reshape(B, N, 2, C)
        a = y[:, :, 0, :]
        b = y[:, :, 1, :]
        return a, b

    def _weighted_fusion(self, y_hsi, y_lid, H, W):
        """可学习的加权平均融合"""
        alpha = torch.sigmoid(self.alpha)  # 限制在0-1之间
        beta = 1.0 - alpha  # 确保权重和为1
        y_fused = alpha * y_hsi + beta * y_lid
        return y_fused

    def forward(self, hsi_feat, lidar_feat):
        # 形状一致性检查
        assert hsi_feat.shape == lidar_feat.shape

        # 展平为序列
        seq_hsi, H, W = self._to_seq(hsi_feat)  # [B,N,C]
        seq_lid, _, _ = self._to_seq(lidar_feat)  # [B,N,C]

        # 位置交错 -> [B,2N,C]
        seq_cat = self._interleave(seq_hsi, seq_lid)
        # seq_cat = seq_cat + self.pos_encoder[:, :seq_cat.size(1), :]

        # Mamba + 残差 + FFN
        x = self.norm_pre(seq_cat)
        y = self.mamba(x)
        y = self.norm_post(y + x)
        y = y + self.ffn(y)  # [B,2N,C]

        # 按对儿拆回 -> [B,N,C], [B,N,C]
        y_hsi, y_lid = self._deinterleave(y)

        # 逐位置融合
        if self.fuse == "mean":
            y_fused = (y_hsi + y_lid) / 2.0
        elif self.fuse == "sum":
            y_fused = y_hsi + y_lid
        elif self.fuse == "hsi":
            y_fused = y_hsi
        elif self.fuse == "lidar":
            y_fused = y_lid
        elif self.fuse == "weighted":
            y_fused = self._weighted_fusion(y_hsi, y_lid, H, W)
        else:
            raise ValueError(f"Unknown fusion method: {self.fuse}")

        # 还原空间
        out = self._to_map(y_fused, H, W)  # [B,C,H,W]
        return out


def class_aware_contrastive_loss(hsi, lidar, text, y, logit_scale):
    """保留每个样本的配对正样本和所有异类负样本，双向忽略同类非对角项。"""
    labels = y.reshape(-1)
    targets = torch.arange(labels.numel(), device=labels.device)
    valid_mask = labels[:, None].ne(labels[None, :])
    valid_mask.fill_diagonal_(True)
    text_n = F.normalize(text, dim=1)

    def bidirectional(visual):
        logits = logit_scale * (F.normalize(visual, dim=1) @ text_n.t())
        logits = logits.masked_fill(~valid_mask, float('-inf'))
        return (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets)) / 2

    return (bidirectional(hsi) + bidirectional(lidar)) / 2


class GeoMSNet(nn.Module):
    """双尺度 MRIS 融合、PMSC 文本学习和视觉语义校准。"""

    def __init__(self, patch_size, band1, band2, num_classes,
                 embed_dim=128, context_length=77, clip_width=512, transformer_width=64):
        super().__init__()
        self.patch_size = patch_size
        self.band1 = band1
        self.band2 = band2
        # 模板随模型移动到目标设备，保存权重时跳过可重新提取的冻结特征。
        self.register_buffer("clip_features", None, persistent=False)
        self.register_buffer("eot_positions", None, persistent=False)
        self.modality_specific_feature_extractor = ModalitySpecificFeatureExtractor(band1, band2, embed_dim)
        self.classifier_direct = CNN_Classifier(num_classes)  # 用于简单相加分支
        self.classifier_original = CNN_Classifier(num_classes)  # 用于MRIS融合分支
        self.classifier_low = CNN_Classifier(num_classes)  # 用于下采样MRIS融合分支
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.text_encoder = PMSCTextEncoder(embed_dim, clip_width, transformer_width)
        self.decoder_hsi = PMSCTextDecoder(embed_dim, context_length, transformer_width)
        self.decoder_lidar = PMSCTextDecoder(embed_dim, context_length, transformer_width)
        self.mse = nn.MSELoss()

        # ========== MRIS：共配准交错序列建模 ==========
        # 原始尺度 MRIS
        self.mris_original = MRISFusionModule(embed_dim=64, fuse="mean")
        # 低尺度 MRIS（先池化，再进行交错序列建模）
        self.pool = nn.MaxPool2d(2)
        self.mris_low = MRISFusionModule(embed_dim=64, fuse="mean")
        # =======================================

    @classmethod
    def from_dataset(cls, dataset, patch_size, band1, band2, device, num_classes=None):
        """按数据集选择模板，预提取 CLIP 特征后构建网络。"""
        if dataset not in PMSC_MULTI_TEMPLATES:
            raise ValueError(f"未知数据集 {dataset}，可选数据集为 {list(PMSC_MULTI_TEMPLATES)}")
        templates = PMSC_MULTI_TEMPLATES[dataset]
        if num_classes is not None and num_classes != len(templates):
            raise ValueError(f"模板类别数 {len(templates)} 与数据集类别数 {num_classes} 不一致")
        features, eot = precompute_clip_templates(templates, device)
        net = cls(patch_size, band1, band2, len(templates),
                  context_length=features.size(-2), clip_width=features.size(-1)).to(device)
        net.clip_features = features
        net.eot_positions = eot
        return net

    def _template_cache(self):
        if self.clip_features is None or self.eot_positions is None:
            raise RuntimeError("请使用 GeoMSNet.from_dataset(...) 创建带文本模板的模型")
        return self.clip_features, self.eot_positions

    def print_model_complexity(self):
        """统计参数量和推理计算量。"""
        return print_model_complexity(
            self, self.patch_size, self.band1, self.band2, self.logit_scale.device
        )

    def complementary_mask(self, img_feat, txt_feat, keep_ratio=0.8):
        """先做一对一全局匹配，再将得分最高的视觉坐标填入匹配的文本位置。"""
        if img_feat.ndim != 2 or img_feat.shape != txt_feat.shape:
            raise ValueError("互补重构要求视觉和文本特征均为相同形状的 [B, d]")
        if not 0 <= keep_ratio <= 1:
            raise ValueError("keep_ratio 必须在 [0, 1] 内")

        # 每个模态、每个批次独立求解。只有离散索引选择不参与反向传播。
        with torch.no_grad():
            sim = cal_similarity(img_feat, txt_feat).float().cpu().numpy()
            text_idx, visual_idx = linear_sum_assignment(sim, maximize=True)
            k = math.floor(txt_feat.size(1) * keep_ratio)
            top = np.argsort(-sim[text_idx, visual_idx], kind="stable")[:k]
            pairs = np.stack((text_idx[top], visual_idx[top]))
            dst, src = torch.as_tensor(pairs, dtype=torch.long, device=txt_feat.device)

        return txt_feat.index_copy(1, dst, img_feat.index_select(1, src))

    def _forward_visual(self, data1, data2):
        """共享一次视觉前向计算，返回三个分支、融合分数和两路特征。"""
        data1 = data1.permute(0, 3, 1, 2)
        data2 = data2.permute(0, 3, 1, 2)
        out1, out2, feat1, feat2 = self.modality_specific_feature_extractor(data1, data2)

        # 分支1：简单相加
        add = (out1 + out2)/2.0

        # 分支2：原始尺度 MRIS
        fused = self.mris_original(out1, out2)  # [B,64,H,W]

        # 分支3：下采样 -> 低尺度 MRIS -> 上采样
        # 注意：下采样后特征图尺寸减半，MRIS融合输出后需要上采样回原尺寸才能与低分辨率路径分类器兼容。
        # 低分辨率路径分类器输入要求 [B,64,H,W]，所以要对 fused_pool 进行上采样。
        out1_pool = self.pool(out1)
        out2_pool = self.pool(out2)
        fused_pool = self.mris_low(out1_pool, out2_pool)  # [B,64,H/2,W/2]
        # 上采样到原始分辨率（使用双线性插值）
        fused_pool = F.interpolate(fused_pool, size=out1.shape[2:], mode='bilinear', align_corners=False)

        # 三个分类器
        z_1 = self.classifier_direct(add)
        z_2 = self.classifier_original(fused)
        z_3 = self.classifier_low(fused_pool)

        # 分支级简单平均（替代原来的类别级加权）
        z_v = (z_1 + z_2 + z_3) / 3.0
        return z_1, z_2, z_3, z_v, feat1, feat2

    def forward(self, data1, data2, text=None, y=None):
        """返回三个分支分数、融合分数、重构损失和对比损失。"""
        z_1, z_2, z_3, z_v, feat1, feat2 = self._forward_visual(data1, data2)

        # ---------- PMSC：训练阶段视觉-语言语义学习 ----------
        if self.training:
            if text is None or y is None:
                raise ValueError("PMSC 训练需要模板特征、EOT 位置和类别标签")
            txt_feat, reconstruction_target = self.text_encoder(*text)
            loss_c = class_aware_contrastive_loss(feat1, feat2, txt_feat, y, self.logit_scale.exp())

            fused1 = self.complementary_mask(feat1, txt_feat)
            fused2 = self.complementary_mask(feat2, txt_feat)
            dec1 = self.decoder_hsi(fused1)
            dec2 = self.decoder_lidar(fused2)
            re_loss = (self.mse(reconstruction_target, dec1) + self.mse(reconstruction_target, dec2)) / 2
        else:
            loss_c = torch.tensor(0.0, device=data1.device)
            re_loss = torch.tensor(0.0, device=data1.device)
        # ----------------------------------------------------

        # 返回：三个分支的logits（可选），融合后的logits，以及损失
        return z_1, z_2, z_3, z_v, re_loss, loss_c

    def training_loss(self, data1, data2, y):
        """为每个样本随机选择一个同类模板，返回总损失和融合分类分数。"""
        if not self.training:
            raise RuntimeError("训练前请先调用 model.train()")
        features, eot = self._template_cache()
        y = y.long()
        chosen = torch.randint(features.size(1), y.shape, device=y.device)
        text = features[y, chosen], eot[y, chosen]
        p1, p2, p3, z_v, re_loss, con_loss = self(data1, data2, text, y)
        loss_branch = (F.cross_entropy(p1, y) + F.cross_entropy(p2, y)
                       + F.cross_entropy(p3, y))
        loss_fused = F.cross_entropy(z_v, y)
        return loss_branch + loss_fused + re_loss + con_loss, z_v

    @torch.no_grad()
    def build_class_prototypes(self):
        """用当前权重编码各类模板，先按类取平均，再归一化。"""
        features, eot = self._template_cache()
        encoded, _ = self.text_encoder(features.flatten(0, 1), eot.flatten())
        per_class = encoded.view(*eot.shape, -1)
        return F.normalize(per_class.mean(dim=1), dim=1)

    @staticmethod
    def semantic_prototype_calibration(z_v, feat1, feat2, prototypes, alpha=0.5):
        """将视觉分类分数和两路语义相似度分别标准化，再按 alpha 加权。"""
        prototypes = prototypes.to(z_v.device)
        if prototypes.ndim == 3:
            prototypes = prototypes.squeeze(1)
        sim1 = F.normalize(feat1, dim=1) @ prototypes.T
        sim2 = F.normalize(feat2, dim=1) @ prototypes.T
        z_s = (sim1 + sim2) / 2
        return alpha * standardize_logits(z_v) + (1 - alpha) * standardize_logits(z_s)

    @torch.no_grad()
    def predict(self, data1, data2, prototypes=None, alpha=0.5):
        """返回批次预测类别。传入类别原型时启用视觉语义融合。"""
        if self.training:
            raise RuntimeError("推理前请先调用 model.eval()")
        _, _, _, z_v, feat1, feat2 = self._forward_visual(data1, data2)
        if prototypes is None:
            return z_v.softmax(dim=1).argmax(dim=1)
        scores = self.semantic_prototype_calibration(z_v, feat1, feat2, prototypes, alpha)
        return scores.argmax(dim=1)


# ============================== 模型复杂度统计 ==============================
def print_model_complexity(model, patch_size, band1, band2, device):
    """
    打印模型参数量和计算量
    Total Param      : 完整模型总参数
    Trainable Param  : 完整模型可训练参数
    Inference Param  : 测试/推理阶段实际参与 forward 的参数
    FLOPs            : 基于 THOP 的近似推理计算量
    """

    # ==================== 参数量 ====================
    total_params = sum(p.numel() for p in model.parameters())

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    # 真正参与测试阶段 forward 的模块
    inference_modules = [
        model.modality_specific_feature_extractor,
        model.mris_original,
        model.mris_low,
        model.classifier_direct,
        model.classifier_original,
        model.classifier_low,
    ]

    inference_params = sum(
        p.numel()
        for module in inference_modules
        for p in module.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 60)
    print("Model Complexity")
    print("=" * 60)

    print(f"Total Param      : {total_params / 1e3:.3f} K")
    print(f"Trainable Param  : {trainable_params / 1e3:.3f} K")
    print(f"Inference Param  : {inference_params / 1e3:.3f} K")

    # ==================== FLOPs ====================
    mflops = None
    macs = None
    try:
        from thop import profile

        # THOP 会注册统计缓冲区。仅分析副本，确保权重可直接加载到新建模型。
        model = deepcopy(model)

        # 模型输入格式：[B, H, W, C]
        dummy_hsi = torch.randn(
            1, patch_size, patch_size, band1,
            device=device
        )

        dummy_lidar = torch.randn(
            1, patch_size, patch_size, band2,
            device=device
        )

        # 保存模型当前状态
        was_training = model.training
        model.eval()

        # 尽量关闭 Mamba fast path
        mamba_states = []
        for m in model.modules():
            if isinstance(m, Mamba) and hasattr(m, "use_fast_path"):
                mamba_states.append((m, m.use_fast_path))
                m.use_fast_path = False

        with torch.no_grad():
            macs, _ = profile(
                model,
                inputs=(dummy_hsi, dummy_lidar),
                verbose=False
            )

        # 恢复 Mamba 状态
        for m, state in mamba_states:
            m.use_fast_path = state

        # 恢复 train/eval 状态
        model.train(was_training)

        # THOP 默认返回 MACs
        # 这里采用 1 MAC = 2 FLOPs
        mflops = 2.0 * macs / 1e6

        print(f"Computation Cost : {mflops:.3f} MFLOPs")
        print(f"MACs             : {macs / 1e6:.3f} MMACs")

    except ImportError:
        print("Computation Cost : THOP 未安装")
        print("请执行: pip install thop")

    except Exception as e:
        print(f"Computation Cost : FLOPs 统计失败 ({e})")

    print("=" * 60 + "\n")

    return {
        "total_params_k": total_params / 1e3,
        "trainable_params_k": trainable_params / 1e3,
        "inference_params_k": inference_params / 1e3,
        "mflops": mflops,
        "mmacs": None if macs is None else macs / 1e6,
    }


# ============================== PMSC：多模板类别语义 ==============================
PMSC_MULTI_TEMPLATES = {
    'Houston': [
        # 0 Healthy Grass
        [
            "This is healthy grass area.",
            "This is a region covered by dense and vigorously green grass.",
            "This area shows high near-infrared reflectance typical of healthy vegetation.",
            "This region is composed of lush, well-watered natural turf.",
            "This area is located on flat open ground with uniform green coverage.",
            "This is a well-maintained lawn with strong photosynthetic activity.",
            "This region exhibits rich green color in summer growing season.",
            "This is an area of thriving grass with high NDVI value.",
        ],
        # 1 Stressed Grass
        [
            "This is stressed grass area.",
            "This region shows yellowing or browning grass under environmental stress.",
            "This area exhibits reduced near-infrared reflectance due to vegetation stress.",
            "This region contains dehydrated or heat-damaged turf.",
            "This is a dry lawn area often near pavement or under direct sun exposure.",
            "This area has deteriorating grass with reduced chlorophyll content.",
            "This region shows dormant or wilting grass during dry season.",
            "This is a distressed turf area with low vegetation vitality.",
        ],
        # 2 Synthetic Grass
        [
            "This is synthetic grass area.",
            "This region is covered by artificial turf with uniform greenish texture.",
            "This area shows flat and homogeneous spectral response unlike natural vegetation.",
            "This region is composed of man-made plastic or rubber grass fibers.",
            "This is a sports field or playground surface made of artificial turf.",
            "This area serves as a recreational ground with fake grass installation.",
            "This region maintains the same appearance regardless of season.",
            "This is an artificial lawn surface used for athletic facilities.",
        ],
        # 3 Trees
        [
            "This is trees area.",
            "This region is densely covered by tall trees with rich green canopies.",
            "This area exhibits high near-infrared return and textured canopy surface.",
            "This region is composed of woody plants with broad or needle-like leaves.",
            "This is a forested or tree-lined area near roads or parks.",
            "This area provides shade and acts as urban green infrastructure.",
            "This region shows seasonal leaf changes from green to red in autumn.",
            "This is a wooded area with multiple overlapping tree crowns.",
        ],
        # 4 Soil
        [
            "This is soil area.",
            "This region shows exposed bare earth with brownish or reddish color.",
            "This area exhibits low visible reflectance and moderate infrared response.",
            "This region is composed of mineral sediments, clay, or sandy ground.",
            "This is a construction site, farm plot, or bare land without vegetation.",
            "This area has no vegetation cover and shows raw ground surface.",
            "This region may appear darker after rainfall due to moisture absorption.",
            "This is a bare soil patch exposed to erosion or human activity.",
        ],
        # 5 Water
        [
            "This is water area.",
            "This region is covered by standing or flowing water with dark blue appearance.",
            "This area shows very low reflectance across all spectral bands.",
            "This region consists of liquid water such as a pond, lake, or channel.",
            "This is an urban water body surrounded by roads or green spaces.",
            "This area serves as a drainage basin or recreational water feature.",
            "This region appears consistently dark in both visible and infrared imagery.",
            "This is a surface water body with smooth and uniform spectral signature.",
        ],
        # 6 Residential
        [
            "This is residential area.",
            "This region contains houses, apartment buildings, and private yards.",
            "This area shows mixed spectral response from rooftops, lawns, and driveways.",
            "This region is composed of low-rise to mid-rise residential buildings.",
            "This is a suburban neighborhood with regular block patterns.",
            "This area is used for private housing and domestic living.",
            "This region includes gardens, fences, and private green spaces.",
            "This is a housing district with dense but varied built structures.",
        ],
        # 7 Commercial
        [
            "This is commercial area.",
            "This region contains large retail buildings, shopping centers, or offices.",
            "This area shows flat rooftops with HVAC units and strong reflectance.",
            "This region is composed of large-footprint commercial structures.",
            "This is a business district with parking lots and wide access roads.",
            "This area serves retail trade, finance, or service industries.",
            "This region has high impervious surface coverage and low vegetation.",
            "This is a commercial zone with warehouses, stores, or corporate buildings.",
        ],
        # 8 Road
        [
            "This is road area.",
            "This region contains paved road surface for local traffic.",
            "This area shows moderate grey reflectance typical of asphalt or concrete.",
            "This region is composed of paved asphalt or concrete for vehicles.",
            "This is a local street or urban road with lane markings.",
            "This area supports vehicular and pedestrian movement in the city.",
            "This region shows linear patterns with low vegetation on the sides.",
            "This is a paved road surface used for everyday transportation.",
        ],
        # 9 Highway
        [
            "This is highway area.",
            "This region contains wide multi-lane roads with smooth asphalt surface.",
            "This area shows broad linear features with high reflectance at speed.",
            "This region is composed of wide paved expressway with lane dividers.",
            "This is a major arterial road connecting different urban areas.",
            "This area is designed for high-speed long-distance vehicle travel.",
            "This region has elevated or ground-level highway with ramps and bridges.",
            "This is a freeway or expressway with multiple lanes and no traffic lights.",
        ],
        # 10 Railway
        [
            "This is railway area.",
            "This region contains rail tracks with gravel ballast and metal rails.",
            "This area shows narrow linear features with mixed ballast reflectance.",
            "This region is composed of steel rails, sleepers, and gravel bed.",
            "This is a train track corridor running through urban or suburban zones.",
            "This area supports heavy freight or passenger rail transport.",
            "This region has a characteristic double-line pattern with buffer zones.",
            "This is a rail corridor with adjacent overhead power lines or signals.",
        ],
        # 11 Parking Lot 1
        [
            "This is parking lot area.",
            "This region shows a flat paved surface with regular vehicle markings.",
            "This area exhibits high reflectance from light-colored asphalt or concrete.",
            "This region is composed of an open-air impervious parking surface.",
            "This is a large surface parking lot adjacent to commercial buildings.",
            "This area is used to park private and commercial motor vehicles.",
            "This region has regular grid pattern with parking space dividers.",
            "This is an open parking facility with few trees or vegetation.",
        ],
        # 12 Parking Lot 2
        [
            "This is another type of parking lot area.",
            "This region contains a paved parking area with different surface texture.",
            "This area has slightly different spectral response from darker or older pavement.",
            "This region is a secondary parking facility with varied surface material.",
            "This is a parking area with different pavement age or maintenance level.",
            "This area provides vehicle storage with distinct surface characteristics.",
            "This region shows aged or weathered asphalt compared to other lots.",
            "This is a parking surface area with alternative paving material.",
        ],
        # 13 Tennis Court
        [
            "This is tennis court area.",
            "This region shows a rectangular hard court with distinctive boundary lines.",
            "This area exhibits strong reflectance from bright court surface material.",
            "This region is composed of hard acrylic, clay, or rubberized court surface.",
            "This is an athletic facility designed for tennis sport.",
            "This area has bright colored surface with white service line markings.",
            "This region has a fixed rectangular shape with surrounding fencing.",
            "This is a sports court surface with uniform and smooth texture.",
        ],
        # 14 Running Track
        [
            "This is running track area.",
            "This region shows an oval athletic track with reddish rubber surface.",
            "This area exhibits bright and uniform spectral response from track material.",
            "This region is composed of rubberized synthetic surface for athletics.",
            "This is a running track typically surrounding a football or grass field.",
            "This area is used for sprinting, jogging, and athletic competitions.",
            "This region has a distinctive elliptical loop shape viewed from above.",
            "This is an outdoor athletic track with consistent surface material.",
        ],
    ],
    'Muufl': [
        # 0 Trees
        [
            "This is trees area.",
            "This region is covered by scattered or clustered trees with green canopies.",
            "This area exhibits moderate to high near-infrared reflectance from tree foliage.",
            "This region contains woody vegetation with distinct crown shadows.",
            "This is a tree-dominated zone often along roadsides or open fields.",
            "This area provides shade and habitat within the campus environment.",
            "This region shows seasonal leaf variation in visible bands.",
            "This is a woodland patch with irregular canopy texture.",
        ],
        # 1 Mostly Grass
        [
            "This is mostly grass area.",
            "This region is predominantly covered by grassy vegetation with few other plants.",
            "This area shows green reflectance typical of turf but with occasional bare spots.",
            "This region consists of managed or natural grass surfaces.",
            "This is an open lawn or meadow area with uniform low vegetation.",
            "This area is used for recreation or as open space.",
            "This region exhibits moderate photosynthetic activity.",
            "This is a grassy field with high percentage of grass cover.",
        ],
        # 2 Mixed Ground Surface
        [
            "This is mixed ground surface area.",
            "This region contains a combination of grass, soil, gravel, and low vegetation.",
            "This area shows heterogeneous spectral response due to varying materials.",
            "This region is composed of transitional surfaces between vegetated and bare ground.",
            "This is a disturbed or patchy area with no single dominant cover type.",
            "This area may represent construction edges or natural ecotones.",
            "This region has mixed pixel signatures in remote sensing imagery.",
            "This is a ground surface with intermingled natural and exposed elements.",
        ],
        # 3 Dirt and Sand
        [
            "This is dirt and sand area.",
            "This region shows exposed granular material with light brown to tan color.",
            "This area exhibits high visible reflectance and low near-infrared response.",
            "This region is composed of unpacked soil, sand, or fine sediments.",
            "This is a bare ground area without grass or pavement cover.",
            "This area may be a dirt path, sand pit, or construction stockpile.",
            "This region appears bright in visible bands and dark in shortwave infrared.",
            "This is a sandy or dusty surface with loose texture.",
        ],
        # 4 Road
        [
            "This is road area.",
            "This region contains paved surface for vehicle traffic within the campus.",
            "This area shows moderate gray reflectance typical of asphalt or concrete.",
            "This region is composed of paved roadway with lane markings.",
            "This is an internal campus road connecting buildings and parking lots.",
            "This area supports slow-speed vehicular and pedestrian movement.",
            "This region has linear geometry with uniform spectral signature.",
            "This is a paved road surface with occasional curbs and drainage.",
        ],
        # 5 Water
        [
            "This is water area.",
            "This region is covered by small ponds, detention basins, or drainage channels.",
            "This area shows very low reflectance across all spectral bands.",
            "This region consists of standing or slow-moving fresh water.",
            "This is an urban water body surrounded by grass or pavement.",
            "This area appears dark in both visible and infrared imagery.",
            "This region may exhibit sun glint depending on viewing angle.",
            "This is a surface water feature with smooth and uniform spectral response.",
        ],
        # 6 Buildings Shadow
        [
            "This is buildings shadow area.",
            "This region is cast in shadow by adjacent buildings or tall structures.",
            "This area exhibits extremely low visible and infrared reflectance.",
            "This region receives no direct sunlight and appears dark in all bands.",
            "This is a shaded zone on ground, road, or grass surfaces.",
            "This area complicates land cover classification due to reduced illumination.",
            "This region has similar spectral characteristics to dark water.",
            "This is a shadowed surface with minimal radiance reaching the sensor.",
        ],
        # 7 Buildings
        [
            "This is buildings area.",
            "This region contains permanent building structures with flat or pitched roofs.",
            "This area shows high reflectance from roof materials like metal, tile, or membrane.",
            "This region is composed of academic, administrative, or maintenance buildings.",
            "This is an occupied building footprint within the university campus.",
            "This area has sharp edges and rectangular geometry.",
            "This region includes roof vents, HVAC units, and skylights.",
            "This is a built structure with impervious roof surface.",
        ],
        # 8 Sidewalk
        [
            "This is sidewalk area.",
            "This region contains paved pedestrian walkways made of concrete or brick.",
            "This area exhibits bright reflectance from light-colored hard surface.",
            "This region is composed of narrow linear paths adjacent to roads or buildings.",
            "This is a footpath used for walking and light traffic.",
            "This area is often bordered by grass, curbs, or building walls.",
            "This region has uniform texture and high visible albedo.",
            "This is a paved sidewalk surface with occasional shade from trees.",
        ],
        # 9 Yellow Curb
        [
            "This is yellow curb area.",
            "This region shows painted yellow curbstones along road edges or parking lots.",
            "This area exhibits strong yellow spectral response in visible bands.",
            "This region consists of concrete curbs coated with yellow traffic paint.",
            "This is a safety marking for no-parking zones or loading areas.",
            "This area has linear pattern and high contrast against asphalt.",
            "This region appears bright in green and red bands due to yellow pigment.",
            "This is a painted curb surface used for traffic regulation.",
        ],
        # 10 Cloth Panels
        [
            "This is cloth panels area.",
            "This region is covered by fabric panels, tarpaulins, or canvas sheets.",
            "This area shows moderate reflectance with texture from woven material.",
            "This region is composed of synthetic or natural cloth stretched over frames.",
            "This is a temporary cover for construction, equipment, or shade structures.",
            "This area may appear as bright or colored patches in imagery.",
            "This region has a non-rigid, flexible surface unlike roofs or pavement.",
            "This is a textile-based surface with distinct spectral signature from vegetation or concrete.",
        ],
    ],
    'Trento': [
        # 0 Apple Trees
        [
            "This is apple trees area.",
            "This region contains cultivated apple orchards with evenly spaced tree rows.",
            "This area exhibits green canopy reflectance with regular planting patterns.",
            "This region is composed of fruit-bearing apple trees in agricultural land.",
            "This is a managed orchard with pruned trees and visible inter-row soil or grass.",
            "This area shows seasonal flowering and fruit development.",
            "This region has moderate to high near-infrared response during growing season.",
            "This is a temperate fruit tree plantation typical of the Trento region.",
        ],
        # 1 Buildings
        [
            "This is buildings area.",
            "This region contains residential or agricultural buildings with various roof types.",
            "This area shows mixed spectral response from rooftops, walls, and shadows.",
            "This region is composed of low-rise stone, brick, or concrete structures.",
            "This is a built-up area within the Trento landscape.",
            "This area includes farmhouses, barns, or village houses.",
            "This region has impervious surfaces with sharp edges and rectangular footprints.",
            "This is a building cluster surrounded by orchards or vineyards.",
        ],
        # 2 Ground
        [
            "This is ground area.",
            "This region shows bare soil, compacted earth, or unpaved surfaces without vegetation.",
            "This area exhibits moderate brown reflectance typical of mineral soil.",
            "This region is composed of tilled or exposed ground in agricultural zones.",
            "This is a non-vegetated open area such as dirt road or construction patch.",
            "This area may appear brighter when dry and darker when moist.",
            "This region has low near-infrared reflectance compared to green vegetation.",
            "This is a bare ground surface between crops or along field edges.",
        ],
        # 3 Woods
        [
            "This is woods area.",
            "This region is covered by dense natural woodland with mixed tree species.",
            "This area exhibits high near-infrared reflectance from multiple canopy layers.",
            "This region is composed of deciduous or coniferous forest in hilly terrain.",
            "This is a forested area providing ecological buffer and timber resources.",
            "This area shows rough canopy texture and irregular boundaries.",
            "This region has significant shadowing between tree crowns.",
            "This is a woodland patch with natural understory and leaf litter.",
        ],
        # 4 Vineyard
        [
            "This is vineyard area.",
            "This region contains rows of grapevines trained on trellises or poles.",
            "This area shows linear pattern of vegetation with exposed soil between rows.",
            "This region is composed of Vitis vinifera plants for wine production.",
            "This is a cultivated vineyard on slopes or flat terrain around Trento.",
            "This area exhibits seasonal canopy growth from bare stems to full leaves.",
            "This region has moderate near-infrared response varying with growth stage.",
            "This is a grape-growing agricultural field with distinct row structure.",
        ],
        # 5 Roads
        [
            "This is roads area.",
            "This region contains paved or unpaved roadways connecting farms and villages.",
            "This area shows linear gray or brown surfaces with low vegetation.",
            "This region is composed of asphalt, concrete, or gravel roads.",
            "This is a local road network within the Trento study area.",
            "This area supports light traffic and agricultural machinery.",
            "This region has curvilinear geometry with occasional roadside vegetation.",
            "This is a road surface with consistent width and drainage ditches.",
        ],
    ],
}
