# -*- coding: utf-8 -*-
"""
LKA-GFNet-2S: two-source adaptation for HSI + LiDAR classification.

This standalone script integrates the original training code, utility code, and
TriClip/LKA-GFNet network code into one file, while adapting the original
three-source visual pipeline to two sources (HSI + LiDAR).

Supported datasets under --data_root:
    Houston:
        Houston2013_Data/Houston2013_HSI.mat   key: HSI
        Houston2013_Data/Houston2013_DSM.mat   key: DSM
        Houston2013_Data/gt.mat                 key: gt
        Houston2013_Data/Houston2013_TR(.mat)   key: TR_map
        Houston2013_Data/Houston2013_TE(.mat)   key: TE_map

    Muufl:
        MUUFL/HSI.mat                           key: HSI
        MUUFL/LiDAR.mat                         key: LiDAR
        MUUFL/gt.mat                            key: gt
        MUUFL/mask_train_150(.mat)              key: mask_train
        MUUFL/mask_test_150(.mat)               key: mask_test

    Trento:
        Trento/HSI.mat                          key: HSI
        Trento/LiDAR.mat                        key: LiDAR
        Trento/gt.mat                           key: gt
        Trento/TRLabel(.mat)                    key: TRLabel
        Trento/TSLabel(.mat)                    key: TSLabel

Main adaptation principles:
  1) Remove the third visual modality rather than duplicating/zero-filling it.
  2) Keep the original language-assisted semantic learning mechanism.
  3) Keep the original three prediction paths:
       direct feature sum, full-resolution GCN fusion, pooled GCN fusion.
  4) Convert the GCN fusion graph from 3 modalities to 2 modalities.
  5) Keep text reconstruction and image-text contrastive learning for both HSI
     and LiDAR, averaging the two modality losses.
  6) Derive class number directly from the selected dataset.
  7) Use the same classification-map plotting pipeline as the user's other
     comparison methods via myutils.generatepic; training curves remain local.

Example:
    python LKA_GFNet_2S_integrated.py --dataset Houston --runs 1
    python LKA_GFNet_2S_integrated.py --dataset Muufl --runs 10 --plot_curves --plot_maps
    python LKA_GFNet_2S_integrated.py --dataset Trento --runs 10 --plot_maps
"""

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

# Non-interactive backend: identical to the working visualization script.
import matplotlib
matplotlib.use("Agg")

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import torch.utils.data as Data
from scipy.io import loadmat
from sklearn.metrics import confusion_matrix

try:
    import clip
except ImportError as exc:
    raise ImportError(
        "OpenAI CLIP is required. Install the same CLIP package used by the "
        "original LKA-GFNet/TriClip code."
    ) from exc

try:
    from einops import rearrange
except ImportError as exc:
    raise ImportError("einops is required: pip install einops") from exc

try:
    from mamba_ssm import Mamba
except ImportError as exc:
    raise ImportError(
        "mamba_ssm is required by the original text encoder/decoder."
    ) from exc


# =============================================================================
# Plot configuration
# =============================================================================
# Centralized so it can be made identical to another project by changing only
# this dictionary. The defaults are paper-friendly and saved at high DPI.
PLOT_RC = {
    "font.family": "Times New Roman",
    "font.size": 12,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 10,
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
}


def _get_plt():
    import matplotlib.pyplot as plt
    plt.rcParams.update(PLOT_RC)
    return plt


# =============================================================================
# Reproducibility / device
# =============================================================================
def get_device(ordinal: int) -> torch.device:
    if ordinal < 0:
        print("Computation on CPU")
        return torch.device("cpu")
    if torch.cuda.is_available():
        print(f"Computation on CUDA GPU device {ordinal}")
        return torch.device(f"cuda:{ordinal}")
    print("/!\\ CUDA was requested but is not available. Using CPU. /!\\")
    return torch.device("cpu")


def seed_worker(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    # Keep deterministic behavior close to the original code when possible.
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# =============================================================================
# Dataset loading
# =============================================================================
def _resolve_mat_path(path: Path) -> Path:
    """Accept both explicit .mat paths and extension-less paths."""
    if path.exists():
        return path
    if path.suffix.lower() != ".mat":
        mat_path = Path(str(path) + ".mat")
        if mat_path.exists():
            return mat_path
    raise FileNotFoundError(f"MAT file not found: {path}")


def _load_mat(path: Path, key: str) -> np.ndarray:
    path = _resolve_mat_path(path)
    obj = loadmat(str(path))
    if key not in obj:
        available = [k for k in obj.keys() if not k.startswith("__")]
        raise KeyError(
            f"Key '{key}' not found in {path}. Available keys: {available}"
        )
    return np.asarray(obj[key])


def _ensure_hwc(data: np.ndarray, spatial_shape: Tuple[int, int], name: str) -> np.ndarray:
    """Convert a 2-D/3-D modality to H x W x C matching the label map."""
    data = np.asarray(data)
    if data.ndim == 2:
        if tuple(data.shape) != tuple(spatial_shape):
            if tuple(data.T.shape) == tuple(spatial_shape):
                data = data.T
            else:
                raise ValueError(
                    f"{name} shape {data.shape} cannot match label shape {spatial_shape}."
                )
        return data[..., np.newaxis]

    if data.ndim != 3:
        raise ValueError(f"{name} must be 2-D or 3-D, got shape {data.shape}.")

    if tuple(data.shape[:2]) == tuple(spatial_shape):
        return data

    # Robustly handle HDF5/Matlab axis orders without hard-coding one dataset.
    from itertools import permutations

    for perm in permutations(range(3)):
        transposed = np.transpose(data, perm)
        if tuple(transposed.shape[:2]) == tuple(spatial_shape):
            print(f"[Info] Transpose {name}: {data.shape} -> {transposed.shape}, perm={perm}")
            return transposed

    raise ValueError(
        f"Unable to align {name} shape {data.shape} with label shape {spatial_shape}."
    )


def minmax_normalize(data: np.ndarray) -> np.ndarray:
    data = np.asarray(data, dtype=np.float32)
    data_min = float(np.min(data))
    data_max = float(np.max(data))
    if data_max <= data_min:
        return np.zeros_like(data, dtype=np.float32)
    return ((data - data_min) / (data_max - data_min)).astype(np.float32)


def get_dataset(
    dataset_name: str,
    data_root: str = r"D:\multmodelF\dataset1",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
    """
    Returns:
        hsi, lidar, gt_full, gt_train, gt_test, class_names
    """
    root = Path(data_root)
    name = dataset_name.lower()

    if name in {"houston", "houston2013"}:
        base = root / "Houston2013_Data"
        hsi = _load_mat(base / "Houston2013_HSI.mat", "HSI")
        lidar = _load_mat(base / "Houston2013_DSM.mat", "DSM")
        gt_full = _load_mat(base / "gt.mat", "gt")
        gt_train = _load_mat(base / "Houston2013_TR", "TR_map")
        gt_test = _load_mat(base / "Houston2013_TE", "TE_map")
        class_names = [
            "Healthy Grass", "Stressed Grass", "Synthetic Grass", "Trees",
            "Soil", "Water", "Residential", "Commercial", "Road", "Highway",
            "Railway", "Parking Lot 1", "Parking Lot 2", "Tennis Court",
            "Running Track",
        ]

    elif name in {"muufl", "muufl", "muufl_gulfport"}:
        base = root / "MUUFL"
        hsi = _load_mat(base / "HSI.mat", "HSI")
        lidar = _load_mat(base / "LiDAR.mat", "LiDAR")
        gt_full = _load_mat(base / "gt.mat", "gt")
        gt_train = _load_mat(base / "mask_train_150", "mask_train")
        gt_test = _load_mat(base / "mask_test_150", "mask_test")
        class_names = [
            "Trees", "Mostly Grass", "Mixed Ground Surface", "Dirt and Sand",
            "Road", "Water", "Buildings Shadow", "Buildings", "Sidewalk",
            "Yellow Curb", "Cloth Panels",
        ]

    elif name == "trento":
        base = root / "Trento"
        hsi = _load_mat(base / "HSI.mat", "HSI")
        lidar = _load_mat(base / "LiDAR.mat", "LiDAR")
        gt_full = _load_mat(base / "gt.mat", "gt")
        gt_train = _load_mat(base / "TRLabel", "TRLabel")
        gt_test = _load_mat(base / "TSLabel", "TSLabel")
        class_names = [
            "Apple Trees", "Buildings", "Ground", "Woods", "Vineyard", "Roads"
        ]

    else:
        raise ValueError(
            f"Unknown dataset '{dataset_name}'. Supported: Houston, Muufl, Trento."
        )

    gt_full = np.asarray(gt_full).squeeze().astype(np.int64)
    gt_train = np.asarray(gt_train).squeeze().astype(np.int64)
    gt_test = np.asarray(gt_test).squeeze().astype(np.int64)

    if gt_train.shape != gt_test.shape:
        raise ValueError(
            f"Train/test label shapes differ: {gt_train.shape} vs {gt_test.shape}."
        )
    spatial_shape = tuple(gt_train.shape)

    if gt_full.shape != gt_train.shape:
        print(
            f"[Warning] Full GT shape {gt_full.shape} differs from split shape "
            f"{gt_train.shape}; using max(train, test) for visualization."
        )
        gt_full = np.maximum(gt_train, gt_test)

    hsi = _ensure_hwc(hsi, spatial_shape, "HSI")
    lidar = _ensure_hwc(lidar, spatial_shape, "LiDAR")

    hsi = minmax_normalize(hsi)
    lidar = minmax_normalize(lidar)

    n_classes = len(class_names)
    max_label = int(max(gt_train.max(initial=0), gt_test.max(initial=0)))
    if max_label > n_classes:
        raise ValueError(
            f"Label value {max_label} exceeds class count {n_classes} for {dataset_name}."
        )

    print("=" * 72)
    print(f"Dataset        : {dataset_name}")
    print(f"Data root      : {root}")
    print(f"HSI shape      : {hsi.shape}")
    print(f"LiDAR shape    : {lidar.shape}")
    print(f"GT shape       : {gt_full.shape}")
    print(f"Classes        : {n_classes}")
    print(f"Train samples  : {int(np.sum(gt_train > 0))}")
    print(f"Test samples   : {int(np.sum(gt_test > 0))}")
    print("=" * 72)

    return hsi, lidar, gt_full, gt_train, gt_test, class_names


# =============================================================================
# Original utility functions
# =============================================================================
class AverageMeter:
    def __init__(self):
        self.reset()

    def reset(self):
        self.avg = 0.0
        self.sum = 0.0
        self.cnt = 0

    def update(self, val, n: int = 1):
        val = float(val)
        self.sum += val * n
        self.cnt += n
        self.avg = self.sum / max(self.cnt, 1)


def accuracy(output: torch.Tensor, target: torch.Tensor, topk=(1,)):
    # Here output is already a vector of predicted class indices, preserving the
    # behavior of the original code.
    batch_size = target.size(0)
    pred = output.unsqueeze(1).t()
    correct = pred.eq(target.view(1, -1).expand_as(pred))
    res = []
    for k in topk:
        correct_k = correct[:k].reshape(-1).float().sum(0)
        res.append(correct_k.mul_(100.0 / batch_size))
    return res, target, pred.squeeze(0)


def select_points(mask: np.ndarray, num_classes: int, select_type: str = "normal",
                  ratio: Optional[float] = None, rngsd1: Optional[int] = None):
    select_size = []
    select_pos: Dict[int, np.ndarray] = {}

    if select_type == "normal":
        for i in range(num_classes):
            each_class = np.argwhere(mask == (i + 1))
            select_size.append(each_class.shape[0])
            select_pos[i] = each_class

    elif select_type == "random":
        if ratio is None:
            raise ValueError("ratio is required for random selection")
        rng = random.Random(rngsd1)
        for i in range(num_classes):
            each_class = np.argwhere(mask == (i + 1))
            length_i = each_class.shape[0]
            indices = list(range(length_i))
            n_pick = int(length_i * ratio)
            nums = rng.sample(indices, n_pick) if n_pick > 0 else []
            select_size.append(len(nums))
            select_pos[i] = each_class[nums, :] if nums else np.empty((0, 2), dtype=int)
    else:
        raise ValueError(f"Unknown select_type: {select_type}")

    valid = [select_pos[i] for i in range(num_classes) if len(select_pos[i]) > 0]
    if not valid:
        return np.empty((0, 2), dtype=int), select_size
    total_select_pos = np.concatenate(valid, axis=0).astype(int)
    return total_select_pos, select_size


def mirror_hsi(height: int, width: int, band: int, input_normalize: np.ndarray,
               patch: int = 5) -> np.ndarray:
    """Preserve the reflection-padding behavior of the original implementation."""
    padding = patch // 2
    mirror = np.zeros(
        (height + 2 * padding, width + 2 * padding, band), dtype=np.float32
    )
    mirror[padding:padding + height, padding:padding + width, :] = input_normalize

    for i in range(padding):
        mirror[padding:height + padding, i, :] = input_normalize[:, padding - i - 1, :]
    for i in range(padding):
        mirror[padding:height + padding, width + padding + i, :] = input_normalize[:, width - 1 - i, :]
    for i in range(padding):
        mirror[i, :, :] = mirror[padding * 2 - i - 1, :, :]
    for i in range(padding):
        mirror[height + padding + i, :, :] = mirror[height + padding - 1 - i, :, :]

    print(f"Patch size: {patch}")
    print(f"Padded image shape: {mirror.shape}")
    return mirror


def gain_neighborhood_pixel(mirror_image: np.ndarray, point: np.ndarray, i: int,
                            patch: int = 5) -> np.ndarray:
    x = point[i, 0]
    y = point[i, 1]
    return mirror_image[x:x + patch, y:y + patch, :]


def prepare_data(mirror_image: np.ndarray, label: np.ndarray, band: int,
                 select_point: np.ndarray, patch: int):
    x_select = np.zeros(
        (select_point.shape[0], patch, patch, band), dtype=np.float32
    )
    y_select = np.zeros(select_point.shape[0], dtype=np.int64)
    for i in range(select_point.shape[0]):
        x_select[i] = gain_neighborhood_pixel(mirror_image, select_point, i, patch)
        y_select[i] = int(label[select_point[i, 0], select_point[i, 1]]) - 1
    return x_select, y_select


def cal_results(matrix: np.ndarray):
    shape = matrix.shape
    number = 0
    pe_sum = 0
    aa = np.zeros(shape[0], dtype=np.float64)
    for i in range(shape[0]):
        number += matrix[i, i]
        row_sum = np.sum(matrix[i, :])
        aa[i] = matrix[i, i] / row_sum if row_sum > 0 else 0.0
        pe_sum += np.sum(matrix[i, :]) * np.sum(matrix[:, i])
    total = np.sum(matrix)
    oa = number / total if total > 0 else 0.0
    aa_mean = float(np.mean(aa))
    pe = pe_sum / (total ** 2) if total > 0 else 0.0
    kappa = (oa - pe) / (1 - pe) if pe < 1 else 0.0
    return oa, aa_mean, kappa, aa


def output_metric(tar: np.ndarray, pre: np.ndarray, num_classes: int):
    labels = list(range(num_classes))
    matrix = confusion_matrix(tar, pre, labels=labels)
    oa, aa_mean, kappa, aa = cal_results(matrix)
    return oa, aa_mean, kappa, aa, matrix


def print_args(args_dict: Dict):
    for k, v in args_dict.items():
        print(f"{k}: {v}")



# =============================================================================
# Runtime / GPU-memory measurement
# =============================================================================
def cuda_synchronize(device: torch.device):
    """Synchronize CUDA so elapsed GPU time is measured correctly."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def reset_peak_gpu_memory(device: torch.device):
    """Reset PyTorch peak-memory counters without changing model computation."""
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)


def get_peak_gpu_memory(device: torch.device):
    """
    Return peak allocated GPU memory in MB and its fraction of total device memory.

    This uses torch.cuda.max_memory_allocated(), i.e. memory actively allocated
    by PyTorch tensors, which is the quantity reported by this script as peak
    GPU memory.
    """
    if device.type != "cuda":
        return 0.0, 0.0

    peak_bytes = torch.cuda.max_memory_allocated(device)
    device_index = device.index if device.index is not None else torch.cuda.current_device()
    total_bytes = torch.cuda.get_device_properties(device_index).total_memory

    peak_mb = peak_bytes / (1024 ** 2)
    peak_pct = 100.0 * peak_bytes / max(total_bytes, 1)
    return peak_mb, peak_pct


def format_efficiency_line(prefix: str, elapsed_s: float,
                           peak_mb: float, peak_pct: float) -> str:
    return (
        f"{prefix} Time {elapsed_s:.4f} s | "
        f"Peak GPU Memory {peak_mb:.2f} MB ({peak_pct:.2f}%)"
    )


# =============================================================================
# Inference complexity profiling
# =============================================================================
def print_model_complexity(model: nn.Module,
                           patch_size: int,
                           band_hsi: int,
                           band_lidar: int,
                           device: torch.device):
    """
    Report parameter counts and inference FLOPs for the two-source LKA-GFNet.

    Parameter convention
    --------------------
    Total Param:
        All parameters in the complete training model, including the
        training-only language encoder/decoders.

    Inference Param:
        Parameters participating in sample-wise test-time prediction.
        The text encoder and text decoders are excluded because model.eval()
        follows the visual-only inference pathway implemented in forward().

    FLOPs convention
    ----------------
    PyTorch profiler FLOPs are used as the primary estimate because this model
    contains tensor-level graph operations (e.g. bmm) that module-hook profilers
    such as THOP may not fully count. THOP MACs/MFLOPs are also printed, when
    available, only as a secondary reference.
    """
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    inference_modules = [
        model.cnn_encoder,
        model.cnn_classifier,
        model.cnn_classifier2,
        model.cnn_classifier3,
        model.gcn_fusion,
    ]
    inference_params = sum(
        p.numel()
        for module in inference_modules
        for p in module.parameters()
        if p.requires_grad
    )

    print("\n" + "=" * 72)
    print("Model Complexity")
    print("=" * 72)
    print(f"Total Param       : {total_params / 1e3:.3f} K")
    print(f"Trainable Param   : {trainable_params / 1e3:.3f} K")
    print(f"Inference Param   : {inference_params / 1e3:.3f} K")

    dummy_hsi = torch.randn(
        1, patch_size, patch_size, band_hsi, device=device
    )
    dummy_lidar = torch.randn(
        1, patch_size, patch_size, band_lidar, device=device
    )

    was_training = model.training
    model.eval()

    # Warm-up once so one-time CUDA initialization is not mixed into profiling.
    with torch.no_grad():
        _ = model(dummy_hsi, dummy_lidar, text=None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)

    # Primary FLOPs estimate: PyTorch profiler.
    profiler_flops = None
    try:
        from torch.profiler import profile, ProfilerActivity

        activities = [ProfilerActivity.CPU]
        if device.type == "cuda":
            activities.append(ProfilerActivity.CUDA)

        with profile(
            activities=activities,
            record_shapes=True,
            with_flops=True,
            profile_memory=False,
        ) as prof:
            with torch.no_grad():
                _ = model(dummy_hsi, dummy_lidar, text=None)
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        profiler_flops = sum(
            float(getattr(evt, "flops", 0) or 0)
            for evt in prof.key_averages()
        )
        print(f"Profiler FLOPs    : {profiler_flops / 1e6:.3f} MFLOPs")
    except Exception as exc:
        print(f"Profiler FLOPs    : unavailable ({exc})")

    # Secondary reference: THOP. This may under-count tensor-level graph ops.
    try:
        from thop import profile as thop_profile

        macs, _ = thop_profile(
            model,
            inputs=(dummy_hsi, dummy_lidar),
            verbose=False,
        )
        thop_mflops = 2.0 * macs / 1e6
        print(f"THOP MACs         : {macs / 1e6:.3f} MMACs")
        print(f"THOP FLOPs        : {thop_mflops:.3f} MFLOPs")
    except ImportError:
        print("THOP FLOPs        : THOP not installed (optional)")
    except Exception as exc:
        print(f"THOP FLOPs        : unavailable ({exc})")

    model.train(was_training)
    print("=" * 72 + "\n")

    return {
        "total_params_k": total_params / 1e3,
        "trainable_params_k": trainable_params / 1e3,
        "inference_params_k": inference_params / 1e3,
        "profiler_mflops": None if profiler_flops is None else profiler_flops / 1e6,
    }


# =============================================================================
# Model: two-source adaptation
# =============================================================================
def cal_similarity(image: torch.Tensor, text: torch.Tensor, sigma: float = 10.0):
    x_1 = torch.unsqueeze(image, 1)
    x_2 = torch.unsqueeze(text, 2)
    distance = torch.norm(x_1 - x_2, dim=0)
    similarity = torch.exp(-distance ** 2 / (2 * sigma ** 2))
    return similarity


class CNN_Encoder_2S(nn.Module):
    """Original three visual CNN branches reduced to HSI + LiDAR."""

    def __init__(self, band_hsi: int, band_lidar: int, embed_dim: int):
        super().__init__()

        def branch(in_ch: int):
            return nn.Sequential(
                nn.Conv2d(in_ch, 64, 3, 1, 1),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(),
                nn.Conv2d(64, 64, 3, 1, 1),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(),
                nn.Conv2d(64, 64, 3, 1, 1),
                nn.BatchNorm2d(64),
                nn.LeakyReLU(),
                nn.Dropout(0.5),
            )

        self.hsi_branch = branch(band_hsi)
        self.lidar_branch = branch(band_lidar)
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.fc_hsi = nn.Conv2d(64, embed_dim, 1)
        self.fc_lidar = nn.Conv2d(64, embed_dim, 1)

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor):
        f_h = self.hsi_branch(hsi)
        f_l = self.lidar_branch(lidar)
        v_h = self.fc_hsi(self.gap(f_h)).flatten(1)
        v_l = self.fc_lidar(self.gap(f_l)).flatten(1)
        return f_h, f_l, v_h, v_l


class LayerNorm(nn.LayerNorm):
    def forward(self, x: torch.Tensor):
        orig_type = x.dtype
        ret = super().forward(x.float())
        return ret.to(orig_type)


class Text_Encoder(nn.Module):
    def __init__(self, embed_dim: int, context_length: int, vocab_size: int,
                 transformer_width: int):
        super().__init__()
        self.context_length = context_length
        self.transformer_width = transformer_width
        self.mamba1 = Mamba(
            d_model=transformer_width,
            d_state=16,
            d_conv=4,
            expand=2,
        )
        self.vocab_size = vocab_size
        self.token_embedding = nn.Embedding(vocab_size, transformer_width)
        self.positional_embedding = nn.Parameter(
            torch.empty(self.context_length, transformer_width)
        )
        self.ln_final = LayerNorm(transformer_width)
        self.text_projection = nn.Parameter(
            torch.empty(transformer_width, embed_dim)
        )
        self.dtype = torch.float32
        self.initialize_parameters()

    def initialize_parameters(self):
        nn.init.normal_(self.positional_embedding, std=0.01)
        nn.init.normal_(
            self.text_projection, std=self.transformer_width ** -0.5
        )

    def forward(self, text: torch.Tensor):
        x = self.token_embedding(text).to(self.dtype)
        x = x + self.positional_embedding.to(self.dtype)
        x = self.mamba1(x)
        x = self.ln_final(x).to(self.dtype)
        eos_index = text.argmax(dim=-1)
        batch_index = torch.arange(x.shape[0], device=x.device)
        x = x[batch_index, eos_index] @ self.text_projection
        return x


class Text_Decoder(nn.Module):
    def __init__(self, embed_dim: int = 128, context_length: int = 77,
                 vocab_size: int = 49408, transformer_width: int = 64):
        super().__init__()
        self.context_length = context_length
        self.transformer_width = transformer_width
        self.decoder = nn.Linear(embed_dim, context_length * transformer_width)
        self.mamba1 = Mamba(
            d_model=transformer_width,
            d_state=16,
            d_conv=4,
            expand=2,
        )

    def forward(self, encoded_text: torch.Tensor):
        x = self.decoder(encoded_text)
        x = x.view(x.size(0), self.context_length, self.transformer_width)
        return self.mamba1(x)


class CNN_Classifier(nn.Module):
    def __init__(self, classes: int):
        super().__init__()
        self.conv1 = nn.Sequential(
            nn.Conv2d(64, 32, 1),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(),
            nn.AdaptiveAvgPool2d(1),
        )
        self.conv2 = nn.Conv2d(32, classes, 1)

    def forward(self, x: torch.Tensor):
        x = self.conv1(x)
        x = self.conv2(x)
        return x.view(x.size(0), -1)


class GCN_Fusion_2S(nn.Module):
    """Two-source version of the original tri-source graph fusion module."""

    def __init__(self, in_channel: int = 64):
        super().__init__()
        self.conv_hsi = nn.Conv2d(in_channel, in_channel, 1, padding=0)
        self.conv_lidar = nn.Conv2d(in_channel, in_channel, 1, padding=0)

    @staticmethod
    def knn_similarity(x: torch.Tensor, y: torch.Tensor, method: str,
                       eta: float = 1.0, alpha: float = 0.08,
                       beta: float = 0.01, tau: float = 10.0,
                       prob_threshold: float = 0.8):
        b, n, feature_dim = x.shape

        if method == "euclidean":
            x_expanded = x.unsqueeze(1)
            y_expanded = y.unsqueeze(2)
            d = torch.norm(x_expanded - y_expanded, p=2, dim=3)
        elif method == "cosine":
            x_norm = F.normalize(x, p=2, dim=2)
            y_norm = F.normalize(y, p=2, dim=2)
            similarity = torch.bmm(x_norm, y_norm.transpose(1, 2))
            d = 1 - similarity
        else:
            raise ValueError(f"Unknown distance method: {method}")

        d_max = d.max(dim=2, keepdim=True).values.clamp_min(1e-8)
        d_normalized = d / d_max
        mu = d.mean(dim=(1, 2))
        sigma = d.std(dim=(1, 2))

        prob_d = torch.softmax(-d / tau, dim=2)
        entropy = -torch.sum(prob_d * torch.log(prob_d + 1e-8), dim=2)
        entropy_expanded = entropy.unsqueeze(2).repeat(1, 1, n)
        decay_factor = torch.exp(-eta * entropy_expanded)
        distance_term = beta * (1 - d_normalized) * decay_factor
        threshold = (
            mu.unsqueeze(1).unsqueeze(2)
            + alpha * sigma.unsqueeze(1).unsqueeze(2)
            + distance_term
        )

        probs = torch.softmax(-d / tau, dim=-1)
        sorted_distances, sorted_indices = torch.sort(d, dim=-1)
        sorted_probs = torch.gather(probs, dim=-1, index=sorted_indices)
        cumulative_probs = torch.cumsum(sorted_probs, dim=-1)

        mask = cumulative_probs > prob_threshold
        first_over_index = torch.argmax(mask.int(), dim=-1)
        has_true = mask.any(dim=-1)
        num_edges = torch.where(
            has_true,
            first_over_index,
            torch.tensor(n, device=x.device, dtype=first_over_index.dtype),
        )
        ranks = torch.arange(n, device=x.device).expand(b, n, n)
        mask_selected = ranks < num_edges.unsqueeze(-1)
        adj_mask = torch.zeros((b, n, n), device=x.device, dtype=torch.bool)
        adj_mask.scatter_(-1, sorted_indices, mask_selected)
        final_mask = adj_mask & (d < threshold)
        return final_mask.float()

    def build_knn_adjacency(self, hsi_flat: torch.Tensor, lidar_flat: torch.Tensor):
        a_hh = self.knn_similarity(hsi_flat, hsi_flat, method="euclidean")
        a_ll = self.knn_similarity(lidar_flat, lidar_flat, method="euclidean")
        a_hl = self.knn_similarity(hsi_flat, lidar_flat, method="cosine")
        a_lh = self.knn_similarity(lidar_flat, hsi_flat, method="cosine")
        return a_hh, a_ll, a_hl, a_lh

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor):
        b, c, h, w = hsi.shape
        if lidar.shape != hsi.shape:
            raise ValueError(
                f"GCN fusion expects aligned feature shapes, got {hsi.shape} and {lidar.shape}."
            )

        hsi_flat = hsi.reshape(b, c, -1).permute(0, 2, 1)
        lidar_flat = lidar.reshape(b, c, -1).permute(0, 2, 1)
        a_hh, a_ll, a_hl, a_lh = self.build_knn_adjacency(hsi_flat, lidar_flat)

        hsi_proj = self.conv_hsi(hsi).reshape(b, c, -1).permute(0, 2, 1)
        lidar_proj = self.conv_lidar(lidar).reshape(b, c, -1).permute(0, 2, 1)

        att_hh = torch.bmm(hsi_proj, hsi_proj.transpose(1, 2))
        att_hl = torch.bmm(hsi_proj, lidar_proj.transpose(1, 2))
        att_ll = torch.bmm(lidar_proj, lidar_proj.transpose(1, 2))
        att_lh = torch.bmm(lidar_proj, hsi_proj.transpose(1, 2))

        att_hh = torch.softmax(a_hh * att_hh, dim=2)
        att_hl = torch.softmax(a_hl * att_hl, dim=2)
        att_ll = torch.softmax(a_ll * att_ll, dim=2)
        att_lh = torch.softmax(a_lh * att_lh, dim=2)

        att_h = torch.cat([att_hh, att_hl], dim=2)
        att_l = torch.cat([att_lh, att_ll], dim=2)
        values = torch.cat([hsi_flat, lidar_flat], dim=1)

        out_h = torch.bmm(att_h, values).permute(0, 2, 1).reshape(b, c, h, w)
        out_l = torch.bmm(att_l, values).permute(0, 2, 1).reshape(b, c, h, w)
        return out_h + out_l


class LKAGFNet2S(nn.Module):
    """
    Two-source LKA-GFNet/TriClip adaptation.

    The third visual branch is removed. Language-semantic learning remains
    training-time auxiliary supervision, matching the behavior of the provided
    source code.
    """

    def __init__(self, image_size: int, band_hsi: int, band_lidar: int,
                 num_classes: int, embed_dim: int = 128,
                 context_length: int = 77, vocab_size: int = 49408,
                 transformer_width: int = 64):
        super().__init__()
        self.h = image_size
        self.w = image_size
        self.cnn_encoder = CNN_Encoder_2S(band_hsi, band_lidar, embed_dim)
        self.cnn_classifier = CNN_Classifier(num_classes)
        self.cnn_classifier2 = CNN_Classifier(num_classes)
        self.cnn_classifier3 = CNN_Classifier(num_classes)
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))

        self.encode_text1 = Text_Encoder(
            embed_dim, context_length, vocab_size, transformer_width
        )
        self.decode_text_h = Text_Decoder(
            embed_dim, context_length, vocab_size, transformer_width
        )
        self.decode_text_l = Text_Decoder(
            embed_dim, context_length, vocab_size, transformer_width
        )
        self.mse = nn.MSELoss()
        self.gcn_fusion = GCN_Fusion_2S(in_channel=64)
        self.pooling = nn.MaxPool2d(2)

    @staticmethod
    def complementary_mask(image_emb: torch.Tensor, text_emb: torch.Tensor):
        batch_size_i, emb_dim_i = image_emb.shape
        batch_size_t, emb_dim_t = text_emb.shape
        assert batch_size_i == batch_size_t and emb_dim_i == emb_dim_t

        device = image_emb.device
        text_mask = torch.ones_like(text_emb, dtype=torch.bool, device=device)
        image_mask = torch.zeros_like(text_emb, dtype=torch.bool, device=device)

        similarity = cal_similarity(image_emb, text_emb)
        diagonal = torch.diagonal(similarity)
        k = max(1, math.floor(len(diagonal) * 0.8))
        _, topk_indices = torch.topk(diagonal, k=k, largest=True)

        for idx in topk_indices:
            text_mask[:, idx] = False
            image_mask[:, idx] = True

        image_masked = image_emb * image_mask.float()
        text_masked = text_emb * text_mask.float()

        b, _ = image_emb.shape
        image_visible = image_masked[image_mask].reshape(b, -1)
        text_visible = text_masked[text_mask].reshape(b, -1)
        return image_visible, text_visible, image_mask, text_mask

    def _language_losses(self, v_h: torch.Tensor, v_l: torch.Tensor,
                         text: torch.Tensor):
        text_features = self.encode_text1(text)

        image_visible_h, text_visible_h, image_mask_h, text_mask_h = \
            self.complementary_mask(v_h, text_features)
        image_visible_l, text_visible_l, image_mask_l, text_mask_l = \
            self.complementary_mask(v_l, text_features)

        text_fusion_h = torch.zeros_like(text_features)
        text_fusion_h[text_mask_h] = rearrange(text_visible_h, "b d -> (b d)")
        text_fusion_h[~text_mask_h] = rearrange(image_visible_h, "b d -> (b d)")

        text_fusion_l = torch.zeros_like(text_features)
        text_fusion_l[text_mask_l] = rearrange(text_visible_l, "b d -> (b d)")
        text_fusion_l[~text_mask_l] = rearrange(image_visible_l, "b d -> (b d)")

        decoded_h = self.decode_text_h(text_fusion_h)
        decoded_l = self.decode_text_l(text_fusion_l)
        token_embeddings = self.encode_text1.token_embedding(text)
        re_loss_h = self.mse(token_embeddings, decoded_h)
        re_loss_l = self.mse(token_embeddings, decoded_l)
        re_loss = 0.5 * (re_loss_h + re_loss_l)

        v_h_n = F.normalize(v_h, dim=1)
        v_l_n = F.normalize(v_l, dim=1)
        text_n = F.normalize(text_features, dim=1)
        logit_scale = self.logit_scale.exp()
        labels = torch.arange(v_h.shape[0], device=v_h.device)

        def symmetric_contrastive(v):
            logits_i = logit_scale * v @ text_n.t()
            logits_t = logit_scale * text_n @ v.t()
            return 0.5 * (
                F.cross_entropy(logits_i, labels)
                + F.cross_entropy(logits_t, labels)
            )

        loss_h = symmetric_contrastive(v_h_n)
        loss_l = symmetric_contrastive(v_l_n)
        loss_c = 0.5 * (loss_h + loss_l)
        return re_loss, loss_c

    def forward(self, hsi: torch.Tensor, lidar: torch.Tensor,
                text: Optional[torch.Tensor] = None):
        # Input patches arrive as B x H x W x C, preserving original loader.
        hsi = hsi.permute(0, 3, 1, 2).contiguous()
        lidar = lidar.permute(0, 3, 1, 2).contiguous()

        out_h, out_l, v_h, v_l = self.cnn_encoder(hsi, lidar)
        out_h_low = self.pooling(out_h)
        out_l_low = self.pooling(out_l)

        if self.training:
            if text is None:
                raise ValueError("Training requires tokenized class text.")
            re_loss, loss_c = self._language_losses(v_h, v_l, text)
        else:
            # Keep evaluation purely visual, consistent with the provided source.
            re_loss = torch.zeros((), device=hsi.device)
            loss_c = torch.zeros((), device=hsi.device)

        direct = out_h + out_l
        graph_full = self.gcn_fusion(out_h, out_l)
        graph_low = self.gcn_fusion(out_h_low, out_l_low)

        pred_1 = self.cnn_classifier(direct)
        pred_2 = self.cnn_classifier2(graph_full)
        pred_3 = self.cnn_classifier3(graph_low)
        return pred_1, pred_2, pred_3, re_loss, loss_c


# =============================================================================
# Training / evaluation
# =============================================================================
def decision_fusion(y_pred_1: torch.Tensor, y_pred_2: torch.Tensor,
                    y_pred_3: torch.Tensor) -> torch.Tensor:
    pred_1 = torch.argmax(y_pred_1, dim=1)
    pred_2 = torch.argmax(y_pred_2, dim=1)
    pred_3 = torch.argmax(y_pred_3, dim=1)
    stacked = torch.stack([pred_1, pred_2, pred_3], dim=0)
    mode_values, _ = torch.mode(stacked, dim=0)
    mode_counts = torch.sum(stacked == mode_values.unsqueeze(0), dim=0)
    # Preserve original fallback: use the full-resolution GCN prediction.
    return torch.where(mode_counts >= 2, mode_values, pred_2)


def train_one_epoch(model, train_loader, label_tokens, loss_cal, optimizer, device):
    model.train()
    objs = AverageMeter()
    top1 = AverageMeter()
    tar, pre = [], []

    for hsi, lidar, y in train_loader:
        hsi = hsi.to(device, non_blocking=True)
        lidar = lidar.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()

        optimizer.zero_grad(set_to_none=True)
        text = label_tokens[y.detach().cpu()].to(device, non_blocking=True)
        y1, y2, y3, re_loss, loss_c = model(hsi, lidar, text=text)

        cls_loss = (
            loss_cal(y1, y) + loss_cal(y2, y) + loss_cal(y3, y)
        )
        loss = cls_loss + re_loss + loss_c
        loss.backward()
        optimizer.step()

        final_result = decision_fusion(y1, y2, y3)
        prec1, t, p = accuracy(final_result, y, topk=(1,))
        n = hsi.shape[0]
        objs.update(loss.detach().item(), n)
        top1.update(prec1[0].detach().item(), n)
        tar.append(t.detach().cpu().numpy())
        pre.append(p.detach().cpu().numpy())

    return top1.avg, objs.avg, np.concatenate(tar), np.concatenate(pre)


@torch.no_grad()
def evaluate(model, test_loader, loss_cal, device):
    model.eval()
    tar, pre = [], []
    test_loss = AverageMeter()

    for hsi, lidar, y in test_loader:
        hsi = hsi.to(device, non_blocking=True)
        lidar = lidar.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True).long()

        y1, y2, y3, _, _ = model(hsi, lidar, text=None)
        cls_loss = loss_cal(y1, y) + loss_cal(y2, y) + loss_cal(y3, y)
        final_result = decision_fusion(y1, y2, y3)

        test_loss.update(cls_loss.item(), hsi.shape[0])
        tar.append(y.detach().cpu().numpy())
        pre.append(final_result.detach().cpu().numpy())

    return np.concatenate(tar), np.concatenate(pre), test_loss.avg


# =============================================================================
# Plotting / saving helpers
# =============================================================================
def plot_training_curves(history: Dict[str, Sequence[float]], output_path: Path):
    plt = _get_plt()
    output_path.parent.mkdir(parents=True, exist_ok=True)

    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    epochs = np.arange(1, len(history["train_loss"]) + 1)
    ax.plot(epochs, history["train_loss"], label="Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.legend(frameon=False)
    fig.savefig(output_path)
    plt.close(fig)

    acc_path = output_path.with_name(output_path.stem + "_oa" + output_path.suffix)
    fig, ax = plt.subplots(figsize=(6.0, 4.0))
    ax.plot(epochs, history["train_oa"], label="Training OA")
    if history.get("test_epoch"):
        ax.plot(history["test_epoch"], history["test_oa"], label="Test OA")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("OA")
    ax.legend(frameon=False)
    fig.savefig(acc_path)
    plt.close(fig)


def _categorical_cmap(num_classes: int):
    plt = _get_plt()
    from matplotlib.colors import ListedColormap

    base = plt.get_cmap("tab20", max(num_classes, 1))
    colors = [(1.0, 1.0, 1.0, 1.0)] + [base(i) for i in range(num_classes)]
    return ListedColormap(colors)


def save_classification_map(label_map: np.ndarray, num_classes: int,
                            output_path: Path, title: Optional[str] = None):
    plt = _get_plt()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmap = _categorical_cmap(num_classes)
    h, w = label_map.shape
    aspect = max(w / max(h, 1), 1e-6)
    fig_w = 7.0
    fig_h = max(2.2, min(7.0, fig_w / aspect))
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    ax.imshow(label_map, cmap=cmap, vmin=0, vmax=num_classes, interpolation="nearest")
    if title:
        ax.set_title(title)
    ax.axis("off")
    fig.savefig(output_path, pad_inches=0.02)
    plt.close(fig)


def predictions_to_map(pred: np.ndarray, positions: np.ndarray,
                       shape: Tuple[int, int]) -> np.ndarray:
    out = np.zeros(shape, dtype=np.int64)
    if len(pred) != len(positions):
        raise ValueError(f"Prediction count {len(pred)} != position count {len(positions)}")
    out[positions[:, 0], positions[:, 1]] = pred.astype(np.int64) + 1
    return out


@torch.no_grad()
def generate_full_prediction_map_lka(
    model: nn.Module,
    hsi: np.ndarray,
    lidar: np.ndarray,
    device: torch.device,
    patch_size: int,
    batch_size: int,
) -> np.ndarray:
    """Predict every spatial pixel for a dense classification map.

    This mirrors the user's working classification-map pipeline: both modalities
    use the same reflection padding as training, every pixel is evaluated, and
    the output map stores 1-based class indices. LKA-GFNet-2S remains purely
    visual at inference; text is used only during training, matching the original
    LKA-GFNet behavior retained in this adaptation.
    """
    model.eval()
    height, width = hsi.shape[:2]
    hsi_pad = mirror_hsi(height, width, hsi.shape[2], hsi, patch=patch_size)
    lidar_pad = mirror_hsi(height, width, lidar.shape[2], lidar, patch=patch_size)

    pred_map = np.zeros((height, width), dtype=np.int32)
    hsi_batch, lidar_batch, positions = [], [], []
    total_pixels = height * width
    processed = 0

    def _flush():
        nonlocal processed
        if not positions:
            return
        x_h = torch.from_numpy(np.stack(hsi_batch, axis=0)).float().to(device)
        x_l = torch.from_numpy(np.stack(lidar_batch, axis=0)).float().to(device)
        y1, y2, y3, _, _ = model(x_h, x_l, text=None)
        pred = decision_fusion(y1, y2, y3).detach().cpu().numpy() + 1
        for idx, (row, col) in enumerate(positions):
            pred_map[row, col] = int(pred[idx])
        processed += len(positions)
        hsi_batch.clear()
        lidar_batch.clear()
        positions.clear()

    print(f"Generating dense classification map: {total_pixels} pixels ...")
    progress_step = max(total_pixels // 10, 1)
    next_report = progress_step

    for row in range(height):
        for col in range(width):
            hsi_batch.append(hsi_pad[row:row + patch_size, col:col + patch_size, :])
            lidar_batch.append(lidar_pad[row:row + patch_size, col:col + patch_size, :])
            positions.append((row, col))

            if len(positions) >= batch_size:
                _flush()
                if processed >= next_report:
                    print(f"  progress: {processed}/{total_pixels} ({100.0 * processed / total_pixels:.1f}%)")
                    next_report += progress_step

    _flush()
    print(f"Dense prediction completed: {processed}/{total_pixels} pixels")
    return pred_map


def render_same_style_classification_figures(
    gt_full: np.ndarray,
    pred_map: np.ndarray,
    hsi: np.ndarray,
    lidar: np.ndarray,
    dataset_name: str,
):
    """Use exactly the same plotting entry points as the user's working code.

    Expected local module:
        myutils/generatepic.py
    with:
        create_colored_classified_image
        all_create_colored_classified_image
        process_and_display_image
        plot_category_colors
    """
    try:
        from myutils.generatepic import (
            create_colored_classified_image,
            all_create_colored_classified_image,
            process_and_display_image,
            plot_category_colors,
        )
    except ImportError as exc:
        raise ImportError(
            "--plot_maps requires your existing myutils.generatepic module. "
            "Place this script in the same project environment where your other "
            "comparison-method plotting code already runs."
        ) from exc

    print("Generating ground-truth classification figure ...")
    create_colored_classified_image(gt_full, dataset_name)
    print("Generating prediction classification figure ...")
    all_create_colored_classified_image(pred_map, dataset_name)
    print("Generating HSI/LiDAR display figure ...")
    process_and_display_image(hsi, lidar, 'dual', dataset_name)
    print("Generating category-color legend ...")
    plot_category_colors(dataset_name)
    print("Same-style classification plotting completed.")


def save_run_metrics(path: Path, metrics: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for k, v in metrics.items():
        if isinstance(v, np.ndarray):
            serializable[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            serializable[k] = v.item()
        else:
            serializable[k] = v
    with open(path, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2, ensure_ascii=False)


# =============================================================================
# Data preparation
# =============================================================================
def build_loaders(hsi, lidar, gt_train, gt_test, num_classes, patch_size,
                  batch_size, num_workers=0):
    input_dim_h = hsi.shape[2]
    input_dim_l = lidar.shape[2]
    height, width = hsi.shape[:2]

    input_multimodal = np.concatenate((hsi, lidar), axis=2)
    total_band = input_dim_h + input_dim_l

    pos_train, number_train = select_points(gt_train, num_classes, "normal")
    pos_test, number_test = select_points(gt_test, num_classes, "normal")

    mirror_image = mirror_hsi(
        height, width, total_band, input_multimodal, patch=patch_size
    )
    x_train, y_train = prepare_data(
        mirror_image, gt_train, total_band, pos_train, patch=patch_size
    )
    x_test, y_test = prepare_data(
        mirror_image, gt_test, total_band, pos_test, patch=patch_size
    )

    train_h = x_train[:, :, :, :input_dim_h]
    train_l = x_train[:, :, :, input_dim_h:]
    test_h = x_test[:, :, :, :input_dim_h]
    test_l = x_test[:, :, :, input_dim_h:]

    train_dataset = Data.TensorDataset(
        torch.from_numpy(train_h).float(),
        torch.from_numpy(train_l).float(),
        torch.from_numpy(y_train).long(),
    )
    test_dataset = Data.TensorDataset(
        torch.from_numpy(test_h).float(),
        torch.from_numpy(test_l).float(),
        torch.from_numpy(y_test).long(),
    )

    pin_memory = torch.cuda.is_available()
    train_loader = Data.DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = Data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # Important for reconstruction of the classification map.
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return train_loader, test_loader, pos_train, pos_test, number_train, number_test


# =============================================================================
# One run / multiple runs
# =============================================================================
def run_experiment(args, run_id: int, seed: int, device: torch.device):
    seed_worker(seed)
    hsi, lidar, gt_full, gt_train, gt_test, class_names = get_dataset(
        args.dataset, args.data_root
    )
    num_classes = len(class_names)

    train_loader, test_loader, pos_train, pos_test, _, _ = build_loaders(
        hsi, lidar, gt_train, gt_test, num_classes,
        args.patch_size, args.batch_size, args.num_workers
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Test samples : {len(test_loader.dataset)}")

    embed_dim = 128
    context_length = 77
    vocab_size = 49408
    transformer_width = 64

    # One text prompt per class, retaining the original LKA-GFNet/TriClip setup.
    label_tokens = clip.tokenize(
        [f"This is {name} area." for name in class_names]
    )

    model = LKAGFNet2S(
        image_size=args.patch_size,
        band_hsi=hsi.shape[2],
        band_lidar=lidar.shape[2],
        num_classes=num_classes,
        embed_dim=embed_dim,
        context_length=context_length,
        vocab_size=vocab_size,
        transformer_width=transformer_width,
    ).to(device)

    # -------------------------------------------------------------------------
    # Complexity statistics used for the Params/FLOPs comparison figure.
    # This is measurement-only and does not change training or inference logic.
    # -------------------------------------------------------------------------
    print_model_complexity(
        model=model,
        patch_size=args.patch_size,
        band_hsi=hsi.shape[2],
        band_lidar=lidar.shape[2],
        device=device,
    )

    loss_cal = nn.CrossEntropyLoss().to(device)
    optimizer = optim.Adam(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = optim.lr_scheduler.StepLR(
        optimizer,
        step_size=max(1, args.num_epoch // 10),
        gamma=args.gamma,
    )

    run_dir = Path(args.output_dir) / args.dataset / f"run_{run_id:02d}_seed_{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = run_dir / "LKA_GFNet_2S_best.pth"

    best_acc = -1.0
    best_epoch = -1
    val_acc = []
    history = {
        "train_loss": [],
        "train_oa": [],
        "train_time_sec": [],
        "train_peak_memory_mb": [],
        "train_peak_memory_pct": [],
        "test_epoch": [],
        "test_oa": [],
        "test_time_sec": [],
        "test_peak_memory_mb": [],
        "test_peak_memory_pct": [],
    }
    t1 = time.time()

    for epoch in range(1, args.num_epoch + 1):
        # -------------------------------------------------------------
        # Training time and peak GPU memory for this epoch.
        # Measurement only; model/loss/optimizer behavior is unchanged.
        # -------------------------------------------------------------
        reset_peak_gpu_memory(device)
        cuda_synchronize(device)
        train_start = time.perf_counter()

        train_acc, train_obj, tar_t, pre_t = train_one_epoch(
            model, train_loader, label_tokens, loss_cal, optimizer, device
        )

        cuda_synchronize(device)
        train_time = time.perf_counter() - train_start
        train_peak_mb, train_peak_pct = get_peak_gpu_memory(device)

        oa1, aa1, kappa1, _, _ = output_metric(tar_t, pre_t, num_classes)
        history["train_loss"].append(train_obj)
        history["train_oa"].append(oa1)
        history["train_time_sec"].append(train_time)
        history["train_peak_memory_mb"].append(train_peak_mb)
        history["train_peak_memory_pct"].append(train_peak_pct)

        print(
            f"Epoch {epoch:03d} | loss {train_obj:.4f} | "
            f"train OA {oa1:.4f} | AA {aa1:.4f} | Kappa {kappa1:.4f}"
        )
        scheduler.step()

        if (epoch % args.test_freq == 0) or (epoch == args.num_epoch):
            # Gradients are not used by evaluation. Clearing them here is
            # equivalent to the zero_grad() at the start of the next training
            # iteration and makes inference-memory measurement representative.
            optimizer.zero_grad(set_to_none=True)

            reset_peak_gpu_memory(device)
            cuda_synchronize(device)
            test_start = time.perf_counter()

            tar_v, pre_v, test_loss = evaluate(
                model, test_loader, loss_cal, device
            )

            cuda_synchronize(device)
            test_time = time.perf_counter() - test_start
            test_peak_mb, test_peak_pct = get_peak_gpu_memory(device)

            oa2, aa2, kappa2, ca2, _ = output_metric(
                tar_v, pre_v, num_classes
            )
            val_acc.append(oa2)
            history["test_epoch"].append(epoch)
            history["test_oa"].append(oa2)
            history["test_time_sec"].append(test_time)
            history["test_peak_memory_mb"].append(test_peak_mb)
            history["test_peak_memory_pct"].append(test_peak_pct)

            print(
                f"  Test | loss {test_loss:.4f} | OA {oa2:.4f} | "
                f"AA {aa2:.4f} | Kappa {kappa2:.4f}"
            )
            if oa2 > best_acc:
                torch.save(model.state_dict(), checkpoint_path)
                best_acc = oa2
                best_epoch = epoch

    elapsed = time.time() - t1

    # -----------------------------------------------------------------
    # Efficiency summary over all measured training/test rounds.
    # -----------------------------------------------------------------
    train_times = np.asarray(history["train_time_sec"], dtype=float)
    train_mem_mb = np.asarray(history["train_peak_memory_mb"], dtype=float)
    train_mem_pct = np.asarray(history["train_peak_memory_pct"], dtype=float)
    test_times = np.asarray(history["test_time_sec"], dtype=float)
    test_mem_mb = np.asarray(history["test_peak_memory_mb"], dtype=float)
    test_mem_pct = np.asarray(history["test_peak_memory_pct"], dtype=float)

    print("\n" + "=" * 72)
    print(f"Table-ready Efficiency Summary [{args.dataset}]")
    print("=" * 72)
    if train_times.size:
        print(f"Train (s/epoch)      : {train_times.mean():.4f}")
        print(f"Train Memory (MB)    : {train_mem_mb.max():.2f}")
        print(f"Train Memory (%)     : {train_mem_pct.max():.2f}")
    if test_times.size:
        print(f"Test (s/test-set)    : {test_times.mean():.4f}")
        print(f"Test Memory (MB)     : {test_mem_mb.max():.2f}")
        print(f"Test Memory (%)      : {test_mem_pct.max():.2f}")
    print("=" * 72)

    state = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(state)

    # Final best-checkpoint test: separately measure whole-test-set inference.
    optimizer.zero_grad(set_to_none=True)
    reset_peak_gpu_memory(device)
    cuda_synchronize(device)
    final_test_start = time.perf_counter()

    tar_v, pre_v, final_test_loss = evaluate(
        model, test_loader, loss_cal, device
    )

    cuda_synchronize(device)
    final_test_time = time.perf_counter() - final_test_start
    final_test_peak_mb, final_test_peak_pct = get_peak_gpu_memory(device)

    oa, aa, kappa, ca, matrix = output_metric(
        tar_v, pre_v, num_classes
    )

    print("Final records:")
    print(f"Best epoch: {best_epoch}")
    print(f"OA: {oa:.4f} | AA: {aa:.4f} | Kappa: {kappa:.4f}")
    print("Per-class accuracy:", ca)
    print(matrix)
    print("\n" + "=" * 72)
    print(f"Final Test Efficiency [{args.dataset}]")
    print("=" * 72)
    print(f"Inference (s)        : {final_test_time:.4f}")
    print(f"Inference Memory(MB) : {final_test_peak_mb:.2f}")
    print(f"Inference Memory(%)  : {final_test_peak_pct:.2f}")
    print("=" * 72)
    print(f"Running Time: {elapsed:.2f}s")

    metrics = {
        "run_id": run_id,
        "seed": seed,
        "dataset": args.dataset,
        "best_epoch": best_epoch,
        "OA": oa,
        "AA": aa,
        "Kappa": kappa,
        "per_class_accuracy": ca,
        "confusion_matrix": matrix,
        "running_time_sec": elapsed,
        "avg_train_time_sec_per_epoch": (
            float(train_times.mean()) if train_times.size else None
        ),
        "max_train_peak_memory_mb": (
            float(train_mem_mb.max()) if train_mem_mb.size else None
        ),
        "max_train_peak_memory_pct": (
            float(train_mem_pct.max()) if train_mem_pct.size else None
        ),
        "avg_test_time_sec_per_testset": (
            float(test_times.mean()) if test_times.size else None
        ),
        "max_test_peak_memory_mb": (
            float(test_mem_mb.max()) if test_mem_mb.size else None
        ),
        "max_test_peak_memory_pct": (
            float(test_mem_pct.max()) if test_mem_pct.size else None
        ),
        "final_test_time_sec": float(final_test_time),
        "final_test_peak_memory_mb": float(final_test_peak_mb),
        "final_test_peak_memory_pct": float(final_test_peak_pct),
        "per_epoch_efficiency": {
            "train_time_sec": history["train_time_sec"],
            "train_peak_memory_mb": history["train_peak_memory_mb"],
            "train_peak_memory_pct": history["train_peak_memory_pct"],
            "test_epoch": history["test_epoch"],
            "test_time_sec": history["test_time_sec"],
            "test_peak_memory_mb": history["test_peak_memory_mb"],
            "test_peak_memory_pct": history["test_peak_memory_pct"],
        },
    }
    save_run_metrics(run_dir / "metrics.json", metrics)

    if args.plot_curves:
        plot_training_curves(history, run_dir / "training_loss.png")

    if args.plot_maps:
        # Dense full-image prediction, matching the user's other comparison methods.
        pred_map = generate_full_prediction_map_lka(
            model=model,
            hsi=hsi,
            lidar=lidar,
            device=device,
            patch_size=args.patch_size,
            batch_size=args.map_batch_size or args.batch_size,
        )
        # Match the user's working visualization code: create the dataset-named
        # target directory because myutils.generatepic saves figures according
        # to dataset_name (e.g., ./Houston, ./Muufl, ./Trento).
        plot_dir = Path(args.dataset)
        plot_dir.mkdir(parents=True, exist_ok=True)

        # Keep both copies: one beside the experiment metrics/checkpoint and one
        # in the visualization target directory used by generatepic.
        np.save(run_dir / "prediction_map.npy", pred_map)
        np.save(plot_dir / "prediction_map.npy", pred_map)

        render_same_style_classification_figures(
            gt_full=gt_full,
            pred_map=pred_map,
            hsi=hsi,
            lidar=lidar,
            dataset_name=args.dataset,
        )

    return metrics


def summarize_runs(all_metrics: List[Dict], output_dir: Path):
    oa = np.array([m["OA"] for m in all_metrics], dtype=float)
    aa = np.array([m["AA"] for m in all_metrics], dtype=float)
    kp = np.array([m["Kappa"] for m in all_metrics], dtype=float)

    # ddof=1 for multi-run sample std; zero for a single debugging run.
    ddof = 1 if len(all_metrics) > 1 else 0
    summary = {
        "runs": len(all_metrics),
        "OA_mean": float(oa.mean()),
        "OA_std": float(oa.std(ddof=ddof)),
        "AA_mean": float(aa.mean()),
        "AA_std": float(aa.std(ddof=ddof)),
        "Kappa_mean": float(kp.mean()),
        "Kappa_std": float(kp.std(ddof=ddof)),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("\n" + "=" * 72)
    print("MULTI-RUN SUMMARY")
    print(f"Runs  : {summary['runs']}")
    print(f"OA    : {summary['OA_mean']:.6f} ± {summary['OA_std']:.6f}")
    print(f"AA    : {summary['AA_mean']:.6f} ± {summary['AA_std']:.6f}")
    print(f"Kappa : {summary['Kappa_mean']:.6f} ± {summary['Kappa_std']:.6f}")
    print("=" * 72)
    return summary


# =============================================================================
# CLI
# =============================================================================
def build_parser():
    parser = argparse.ArgumentParser("LKA-GFNet-2S")
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--runs", type=int, default=1,
                        help="Use 1 for debugging; use 10 for final paper statistics.")
    parser.add_argument("--test_freq", type=int, default=5)
    parser.add_argument("--num_epoch", type=int, default=500)
    parser.add_argument("--learning_rate", type=float, default=5e-4)
    parser.add_argument("--gamma", type=float, default=0.9)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--cuda", type=int, default=0)
    parser.add_argument(
        "--dataset",
        choices=["Houston", "Muufl", "Trento"],
        default="Trento",
    )
    parser.add_argument(
        "--data_root",
        type=str,
        default=r"D:\multmodelF\dataset1",
    )
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--patch_size", type=int, default=9)
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument("--output_dir", type=str, default="./results/LKA_GFNet_2S")
    parser.add_argument("--plot_curves", action="store_true")
    parser.add_argument(
        "--plot_maps", "--plot", dest="plot_maps", action="store_true",default=False,
        help="Generate dense full-image classification maps using myutils.generatepic."
    )
    parser.add_argument(
        "--map_batch_size", type=int, default=None,
        help="Batch size for dense full-image prediction; defaults to --batch_size."
    )
    return parser


def main():
    args = build_parser().parse_args()
    if args.runs < 1:
        raise ValueError("--runs must be >= 1")

    device = get_device(args.cuda)
    print_args(vars(args))
    all_metrics = []
    for run_idx in range(args.runs):
        seed = args.seed + run_idx
        print(f"\n######## Run {run_idx + 1}/{args.runs}, seed={seed} ########")
        metrics = run_experiment(args, run_idx + 1, seed, device)
        all_metrics.append(metrics)

    summary_dir = Path(args.output_dir) / args.dataset
    summarize_runs(all_metrics, summary_dir)


if __name__ == "__main__":
    main()

