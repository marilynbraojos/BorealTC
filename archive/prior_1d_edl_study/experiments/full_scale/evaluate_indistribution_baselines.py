#!/usr/bin/env python3
"""
Clean In-Distribution Baseline Evaluation (ZERO Faults Injected) on BorealTC Dataset ONLY
(`data/borealtc` — Clearpath Husky A200; ZERO usage of Vulpi dataset).

Evaluates Clean Baseline EDL 1D-CNN, Clean 3-CNN Deep Ensemble, and the Original BorealTC 2D
Spectrogram CNN (LaRocque et al., IEEE/RSJ IROS 2024) across three progressively stricter
in-distribution validation protocols (with NO faults injected anywhere):

  Protocol A — Existing 80/20 Overlapping Sliding-Window Split (1.0s window, 0.5s stride):
               11,402 train / 2,851 clean test windows (same split as prior Husky EDL benchmarks).
  Protocol B — Exact Original BorealTC Paper Protocol (LaRocque et al., IROS 2024):
               Non-overlapping 5-second blocks -> 5-fold stratified CV -> 1.7s windows (0.1s stride),
               class-balanced (17,954 clean test samples across 5 folds, ZERO timestamp overlap).
               Compared directly against the authors' official saved predictions in
               `borealtc_results/husky/results_CNN_hamming_mw_1.7.npy` AND our PyTorch reproduction.
  Protocol C — Strictest Real-World In-Distribution Check (5-Fold Whole-Run Held-Out CV):
               All 71 driving runs in `data/borealtc` partitioned so entire driving recordings are
               held out per fold (14,253 clean test windows evaluated strictly on unseen runs).

Saves:
  - `metrics/indistribution/indistribution_baseline_comparison.json`
  - `metrics/indistribution/indistribution_baseline_summary.csv`
  - `plots/indistribution/indistribution_baseline_comparison.png`
"""

import argparse
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
import sys
from sklearn.model_selection import StratifiedKFold, train_test_split

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compute_tracker import count_parameters
from src.deep_ensemble_model import DeepEnsembleCNN
from src.edl_model import EvidentialClassifier1D, edl_loss
from experiments.mvp.evaluate_edl import compute_brier_score, compute_ece
from src.husky_dataloader import CHANNELS, HuskyDataset
from utils import preprocessing


CACHE_DIR = Path("metrics/indist_cache")
BOREALTC_DIR = Path("data/borealtc")


# =============================================================================
# 1. ORIGINAL BOREALTC 2D SPECTROGRAM CNN & HAMMING-WINDOW SPECTROGRAM BUILDER
# =============================================================================

class BorealTCOriginal2DCNN(nn.Module):
    """
    Exact PyTorch architecture of `CNNTerrain` from the original BorealTC paper
    (LaRocque et al., IEEE/RSJ IROS 2024, `utils/models.py` lines 295-415):
      - Conv2d(in_size -> in_size, kernel_size=1) + BatchNorm2d + ReLU
      - Conv2d(in_size -> num_filters=32, kernel_size=(3,3), padding="same") + BatchNorm2d + ReLU
      - Flatten -> Linear(32 * n_freq * n_wind -> num_classes=5)
    """

    def __init__(
        self,
        in_size: int = 10,
        num_filters: int = 32,
        filter_size: Tuple[int, int] = (3, 3),
        num_classes: int = 5,
        n_freq: int = 21,
        n_wind: int = 7,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.in_size = in_size
        self.num_filters = num_filters
        self.num_classes = num_classes
        self.n_freq = n_freq
        self.n_wind = n_wind

        self.in_layer = nn.Conv2d(in_size, in_size, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(in_size)
        self.drop1 = nn.Dropout2d(p=dropout)
        self.conv2d1 = nn.Conv2d(in_size, num_filters, kernel_size=filter_size, padding="same")
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.drop2 = nn.Dropout2d(p=dropout)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(num_filters * n_freq * n_wind, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.drop1(F.relu(self.bn1(self.in_layer(x))))
        x = self.drop2(F.relu(self.bn2(self.conv2d1(x))))
        return self.fc(self.flatten(x))

    @torch.no_grad()
    def predict_with_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        logits = self.forward(x)
        probs = F.softmax(logits, dim=-1)
        confidence, preds = torch.max(probs, dim=1)
        max_ent = math.log(self.num_classes)
        entropy = -torch.sum(probs * torch.log(probs + 1e-8), dim=1) / max_ent
        return {
            "probs": probs,
            "preds": preds,
            "confidence": confidence,
            "uncertainty": entropy,
        }


def single_sided_dft_hamming(signal_batch: np.ndarray, hamming: bool = True) -> np.ndarray:
    """
    NumPy 2.x-safe exact reproduction of `utils/frequency.py:DFT()` single-sided magnitude spectrum.
    Input shape: (N, win_len, C) float64 -> Output shape: (N, win_len // 2 + 1, C).
    """
    fftsig = signal_batch.astype(np.float64, copy=True)
    sigsize = fftsig.shape[1]
    if hamming:
        hamm = np.hamming(sigsize)[None, :, None]
        fftsig *= hamm

    dsft = np.fft.fft(fftsig, axis=1)
    mag = np.abs(dsft)
    dsft[mag < 1e-6] = 0.0

    ssft = dsft[:, : sigsize // 2 + 1, :] / sigsize
    if sigsize % 2 == 0:
        ssft[:, 1:-1, :] *= 2.0
    else:
        ssft[:, 1:, :] *= 2.0
    return np.abs(ssft).astype(np.float32)


def compute_multichannel_spectrogram_from_borealtc_dict(
    fold_dict: dict,
    mw: float = 1.7,
    tw: float = 0.4,
    to: float = 0.2,
    hamming: bool = True,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Exact reproduction of `utils/frequency.py:multichannel_spectrogram` for BorealTC (100 Hz IMU + 6.5 Hz Pro),
    returning spectrogram array of shape (N, C=10, n_freq=21, n_wind=7) and integer labels (N,).
    """
    twto = tw - to
    n_windows = int((mw - tw) // twto + 1)

    def _spect_for_sensor(sens_arr: np.ndarray, sf: float) -> np.ndarray:
        time_part = sens_arr[0, :, 4].astype(np.float64)
        t0 = time_part[0] + twto * np.arange(n_windows)
        win_len = int(tw * sf)
        lim0 = np.abs(time_part - t0[:, None]).argmin(axis=1)
        limits = np.vstack([lim0, lim0 + win_len]).T
        overwin = limits[:, 1] - time_part.size
        limits[overwin > 0, 0] -= overwin[overwin > 0]
        limits[overwin > 0, 1] -= overwin[overwin > 0]

        norms = []
        for lo, hi in limits:
            win = sens_arr[:, lo:hi, 5:].astype(np.float64)
            norms.append(single_sided_dft_hamming(win, hamming=hamming))
        # (N, n_freq, n_wind, C_sens)
        return np.stack(norms, axis=2)

    imu_spect = _spect_for_sensor(fold_dict["imu"], 100.0)  # (N, 21, 7, 6)
    pro_spect = _spect_for_sensor(fold_dict["pro"], 6.5)    # (N, 2, 7, 4)

    # Pad low-frequency pro spectrogram along frequency axis to match hf_shape[1] = 21 (exact `pad_array`)
    out_dim = imu_spect.shape[1]
    old_f = pro_spect.shape[1]
    n_repeats = round(out_dim / old_f)
    pad_dim = n_repeats * old_f
    pro_padded = np.zeros((pro_spect.shape[0], out_dim, pro_spect.shape[2], pro_spect.shape[3]), dtype=np.float32)
    if pad_dim <= out_dim:
        pro_padded[:, :pad_dim, :, :] = np.repeat(pro_spect, n_repeats, axis=1)
        if pad_dim < out_dim:
            pro_padded[:, pad_dim:, :, :] = pro_spect[:, -1:, :, :]
    else:
        pro_padded = np.repeat(pro_spect, n_repeats, axis=1)[:, :out_dim, :, :]

    # Concatenate channels -> (N, n_freq, n_wind, 10), then transpose to PyTorch (N, 10, n_freq, n_wind)
    mcs = np.concatenate([imu_spect, pro_padded], axis=3)
    mcs_chw = np.transpose(mcs, (0, 3, 1, 2)).astype(np.float32)
    labels = fold_dict["imu"][:, 0, 1].astype(np.int64)
    return mcs_chw, labels


def compute_spectrogram_from_10ch_100hz(
    x_10ch: np.ndarray,
    tw_steps: int = 40,
    hop_steps: int = 20,
    hamming: bool = True,
) -> np.ndarray:
    """
    Computes BorealTC-style Hamming-window multi-channel spectrogram from already-aligned
    10-channel 100 Hz windows (N, C=10, T=100) -> (N, C=10, n_freq=21, n_wind=4).
    """
    # x_10ch: (N, 10, T) -> (N, T, 10)
    x_tc = np.transpose(x_10ch, (0, 2, 1))
    n_steps = x_tc.shape[1]
    starts = list(range(0, n_steps - tw_steps + 1, hop_steps))
    norms = [single_sided_dft_hamming(x_tc[:, s : s + tw_steps, :], hamming=hamming) for s in starts]
    # (N, n_freq, n_wind, C) -> (N, C, n_freq, n_wind)
    mcs = np.stack(norms, axis=2)
    return np.transpose(mcs, (0, 3, 1, 2)).astype(np.float32)


def align_borealtc_fold_to_1d_tensors(fold_dict: dict) -> Tuple[np.ndarray, np.ndarray]:
    """
    Converts a BorealTC fold dict (`imu`: (N, 170, 11) @ 100Hz, `pro`: (N, 11, 9) @ 6.5Hz)
    into a 10-channel 100 Hz time-series array of shape (N, 10, 170) with channel order
    matching `husky_dataloader.CHANNELS`: [wx, wy, wz, ax, ay, az, curL, curR, velL, velR].
    """
    imu_vals = fold_dict["imu"][:, :, 5:].astype(np.float32)  # (N, 170, 6): wx, wy, wz, ax, ay, az
    pro_raw = fold_dict["pro"][:, :, 5:].astype(np.float32)   # (N, 11, 4): velL, velR, curL, curR
    # Reorder pro columns from [velL, velR, curL, curR] to [curL, curR, velL, velR]
    pro_vals = pro_raw[:, :, [2, 3, 0, 1]]

    # Upsample 11 steps -> 170 steps via zero-order hold (forward fill matching align_imu_and_pro)
    t_len = imu_vals.shape[1]
    p_len = pro_vals.shape[1]
    idx_map = np.floor(np.linspace(0, p_len - 1e-6, t_len)).astype(np.int64)
    pro_up = pro_vals[:, idx_map, :]  # (N, 170, 4)

    fused = np.concatenate([imu_vals, pro_up], axis=2)  # (N, 170, 10)
    fused_ct = np.transpose(fused, (0, 2, 1)).astype(np.float32)  # (N, 10, 170)
    labels = fold_dict["imu"][:, 0, 1].astype(np.int64)
    return fused_ct, labels


# =============================================================================
# 2. CLEAN NO-FAULT TRAINING & EVALUATION HELPERS
# =============================================================================

def normalize_train_test_zscore(
    x_tr: np.ndarray, x_te: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel standardization fit strictly on training data (zero test leakage)."""
    axes = tuple(i for i in range(x_tr.ndim) if i != 1)
    mean = x_tr.mean(axis=axes, keepdims=True)
    std = np.clip(x_tr.std(axis=axes, keepdims=True), 1e-5, None)
    return (
        torch.from_numpy(((x_tr - mean) / std).astype(np.float32)),
        torch.from_numpy(((x_te - mean) / std).astype(np.float32)),
    )


def normalize_train_test_minmax(
    x_tr: np.ndarray, x_te: np.ndarray
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-channel [0, 1] min-max scaling fit strictly on training spectrograms (matching NormalizeMCS)."""
    axes = tuple(i for i in range(x_tr.ndim) if i != 1)
    mn = x_tr.min(axis=axes, keepdims=True)
    mx = x_tr.max(axis=axes, keepdims=True)
    denom = np.clip(mx - mn, 1e-6, None)
    return (
        torch.from_numpy(((x_tr - mn) / denom).astype(np.float32)),
        torch.from_numpy(((x_te - mn) / denom).astype(np.float32)),
    )


def train_clean_baseline_edl(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    seed: int = 42,
    device: torch.device = torch.device("cpu"),
) -> Tuple[EvidentialClassifier1D, float]:
    """Trains a clean Baseline EDL 1D-CNN with NO faults injected."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    g = torch.Generator().manual_seed(seed)

    model = EvidentialClassifier1D(in_channels=10, num_classes=5).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

    n = len(x_tr)
    t0 = time.perf_counter()
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, generator=g)
        for start in range(0, n, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_tr[idx].to(device)
            by = y_tr[idx].to(device)
            optimizer.zero_grad()
            ev = model(bx)
            loss, _, _ = edl_loss(ev, by, epoch=ep, num_classes=5, annealing_epochs=10)
            loss.backward()
            optimizer.step()
        scheduler.step()
    train_sec = time.perf_counter() - t0
    model.eval()
    return model, train_sec


def train_clean_deep_ensemble(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    epochs: int = 16,
    batch_size: int = 256,
    lr: float = 2.0e-3,
    num_members: int = 3,
    device: torch.device = torch.device("cpu"),
) -> Tuple[DeepEnsembleCNN, float]:
    """Trains a clean 3-CNN Deep Ensemble with NO faults injected."""
    ensemble = DeepEnsembleCNN(num_members=num_members, in_channels=10, num_classes=5).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    seeds = [101, 202, 303][:num_members]
    n = len(x_tr)

    t0 = time.perf_counter()
    for m_idx, member in enumerate(ensemble.members):
        sd = seeds[m_idx]
        torch.manual_seed(sd)
        np.random.seed(sd)
        g = torch.Generator().manual_seed(sd)
        optimizer = torch.optim.AdamW(member.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        for ep in range(1, epochs + 1):
            member.train()
            perm = torch.randperm(n, generator=g)
            for start in range(0, n, batch_size):
                idx = perm[start : start + batch_size]
                bx = x_tr[idx].to(device)
                by = y_tr[idx].to(device)
                optimizer.zero_grad()
                loss = criterion(member(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()

    ensemble.set_temperature(1.25)
    ensemble.eval()
    return ensemble, time.perf_counter() - t0


def train_clean_borealtc_2dcnn(
    x_tr: torch.Tensor,
    y_tr: torch.Tensor,
    max_epochs: int = 35,
    batch_size: int = 128,
    lr: float = 5e-3,
    seed: int = 21,
    device: torch.device = torch.device("cpu"),
) -> Tuple[BorealTCOriginal2DCNN, float]:
    """
    Trains the original BorealTC 2D Spectrogram CNN (`CNNTerrain`, LaRocque et al., IROS 2024)
    using 10% internal validation split, ReduceLROnPlateau (factor=0.1, patience=4),
    gradient clipping=6.0, and early stopping (patience=8) with NO faults injected.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    _, in_size, n_freq, n_wind = x_tr.shape
    model = BorealTCOriginal2DCNN(
        in_size=in_size,
        num_filters=32,
        filter_size=(3, 3),
        num_classes=5,
        n_freq=n_freq,
        n_wind=n_wind,
        dropout=0.0,
    ).to(device)

    # 10% stratified validation split (matching `valid_perc=0.1` in `cnn_train.py`)
    idx_all = np.arange(len(x_tr))
    tr_idx, val_idx = train_test_split(idx_all, test_size=0.10, random_state=seed, stratify=y_tr.numpy())
    x_t, y_t = x_tr[tr_idx], y_tr[tr_idx]
    x_v, y_v = x_tr[val_idx].to(device), y_tr[val_idx].to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.1, patience=4)
    criterion = nn.CrossEntropyLoss()

    g = torch.Generator().manual_seed(seed)
    best_val_loss = float("inf")
    best_state = None
    no_improve = 0

    t0 = time.perf_counter()
    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(len(x_t), generator=g)
        for start in range(0, len(x_t), batch_size):
            idx = perm[start : start + batch_size]
            bx = x_t[idx].to(device)
            by = y_t[idx].to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 6.0)
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_loss = float(criterion(model(x_v), y_v).item())
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-5:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= 8:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, time.perf_counter() - t0


@torch.no_grad()
def predict_clean(model: nn.Module, x_te: torch.Tensor, device: torch.device) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Returns (preds, probs, uncertainty) on clean held-out inputs with zero faults."""
    model.eval()
    preds_l, probs_l, unc_l = [], [], []
    for start in range(0, len(x_te), 256):
        out = model.predict_with_uncertainty(x_te[start : start + 256].to(device))
        preds_l.append(out["preds"].cpu().numpy())
        probs_l.append(out["probs"].cpu().numpy())
        unc_l.append(out["uncertainty"].cpu().numpy())
    return np.concatenate(preds_l), np.concatenate(probs_l), np.concatenate(unc_l)


def compute_clean_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    probs: np.ndarray,
    uncertainty: np.ndarray,
    class_names: List[str],
) -> dict:
    """Computes complete in-distribution classification, calibration, and selective-prediction metrics."""
    num_classes = len(class_names)
    corr = (y_pred == y_true)
    acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_prec = precision_score(y_true, y_pred, average=None, zero_division=0).tolist()
    per_rec = recall_score(y_true, y_pred, average=None, zero_division=0).tolist()
    per_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
    cm = confusion_matrix(y_true, y_pred).tolist()

    ece = float(compute_ece(probs, y_true))
    brier = float(compute_brier_score(probs, y_true, num_classes))

    u_mean = float(np.mean(uncertainty))
    u_ok = float(np.mean(uncertainty[corr])) if np.any(corr) else 0.0
    u_err = float(np.mean(uncertainty[~corr])) if np.any(~corr) else 0.0
    u_ratio = float(u_err / (u_ok + 1e-8))

    # Selective prediction (abstaining on most uncertain examples)
    order = np.argsort(uncertainty)
    sorted_corr = corr[order]
    retention_curve = {}
    for pct in [100, 95, 90, 85, 80, 70]:
        k = max(1, int(math.ceil(len(y_true) * pct / 100.0)))
        retention_curve[str(pct)] = round(float(np.mean(sorted_corr[:k])), 4)

    return {
        "num_test_samples": int(len(y_true)),
        "accuracy": round(acc, 4),
        "macro_f1": round(macro_f1, 4),
        "weighted_f1": round(weighted_f1, 4),
        "per_class_f1": {c: round(v, 4) for c, v in zip(class_names, per_f1)},
        "per_class_precision": {c: round(v, 4) for c, v in zip(class_names, per_prec)},
        "per_class_recall": {c: round(v, 4) for c, v in zip(class_names, per_rec)},
        "confusion_matrix": cm,
        "ece": round(ece, 4),
        "brier": round(brier, 4),
        "mean_uncertainty": round(u_mean, 4),
        "uncertainty_correct": round(u_ok, 4),
        "uncertainty_wrong": round(u_err, 4),
        "uncertainty_ratio": round(u_ratio, 2),
        "selective_accuracy_by_retention_pct": retention_curve,
    }


def profile_model_compute(model: nn.Module, input_shape: Tuple[int, ...], device: torch.device) -> dict:
    """Profiles exact parameters, MACs/MFLOPs (Conv1d, Conv2d, Linear), and B=1 UQ inference latency."""
    p_stats = count_parameters(model)
    macs_list = []

    def conv1d_hook(m, inp, out):
        b, oc, ol = out.shape
        macs_list.append(int(b * oc * ol * m.in_channels * m.kernel_size[0] // m.groups))

    def conv2d_hook(m, inp, out):
        b, oc, oh, ow = out.shape
        macs_list.append(int(b * oc * oh * ow * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups))

    def linear_hook(m, inp, out):
        macs_list.append(int(out.shape[0] * m.in_features * m.out_features))

    hooks = []
    for mod in model.modules():
        if isinstance(mod, nn.Conv1d):
            hooks.append(mod.register_forward_hook(conv1d_hook))
        elif isinstance(mod, nn.Conv2d):
            hooks.append(mod.register_forward_hook(conv2d_hook))
        elif isinstance(mod, nn.Linear):
            hooks.append(mod.register_forward_hook(linear_hook))

    model.eval()
    x = torch.randn(input_shape, device=device)
    with torch.no_grad():
        _ = model(x)
    for h in hooks:
        h.remove()

    total_macs = sum(macs_list)
    total_flops = 2 * total_macs

    with torch.no_grad():
        for _ in range(60):
            _ = model.predict_with_uncertainty(x)
        times_ms = []
        for _ in range(300):
            t0 = time.perf_counter()
            _ = model.predict_with_uncertainty(x)
            times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(times_ms)
    mean_ms = float(np.mean(arr))

    return {
        "total_parameters": p_stats["total_parameters"],
        "model_size_kb": p_stats["model_size_kb"],
        "mflops_per_window": round(total_flops / 1e6, 4),
        "b1_uq_mean_ms": round(mean_ms, 4),
        "b1_uq_p95_ms": round(float(np.percentile(arr, 95)), 4),
        "throughput_win_per_sec": round(1000.0 / mean_ms, 1),
    }


# =============================================================================
# 3. PROTOCOL RUNNERS (WITH PER-FOLD CACHING)
# =============================================================================

def load_borealtc_official_folds():
    """Loads ONLY `data/borealtc` using the exact BorealTC 5-second non-overlapping 5-fold split."""
    assert BOREALTC_DIR.exists(), "data/borealtc directory not found!"
    columns = {
        "imu": {"wx": True, "wy": True, "wz": True, "ax": True, "ay": True, "az": True},
        "pro": {"velL": True, "velR": True, "curL": True, "curR": True},
    }
    summary = pd.DataFrame({"columns": pd.Series(columns)})
    terr_dfs = preprocessing.get_recordings(BOREALTC_DIR, summary)
    train_folds, test_folds = preprocessing.partition_data(
        terr_dfs, summary, partition_duration=5, n_splits=5, random_state=21
    )
    aug_train, aug_test = preprocessing.augment_data(
        train_folds, test_folds, summary, moving_window=1.7, stride=0.1, homogeneous=True
    )
    terrains = ["asphalt", "flooring", "ice", "sandy_loam", "snow"]
    return aug_train, aug_test, terrains


def run_protocol_a(device: torch.device):
    """Protocol A: Clean 80/20 overlapping sliding-window split (1.0s, stride 0.5s, 2,851 test windows)."""
    print("\n" + "=" * 96)
    print("  [PROTOCOL A] Clean 80/20 Sliding-Window Split on BorealTC (No Faults Injected)")
    print("=" * 96)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    dataset = HuskyDataset(data_dir=BOREALTC_DIR, window_size=100, step_size=50, channels_first=True)
    class_names = dataset.terrains
    all_labels = [w[1] for w in dataset.windows]
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), test_size=0.20, random_state=42, stratify=all_labels
    )

    x_all = torch.stack([w[0] for w in dataset.windows], dim=0)
    y_all = torch.tensor(all_labels, dtype=torch.long)
    x_tr, y_tr = x_all[train_idx], y_all[train_idx]
    x_te, y_te = x_all[test_idx], y_all[test_idx]
    y_te_np = y_te.numpy()

    # 1. Clean Baseline EDL (load clean no-fault checkpoint `edl_husky_full_baseline.pth`)
    base_edl = EvidentialClassifier1D(in_channels=10, num_classes=5).to(device)
    base_ckpt = torch.load("checkpoints/full_scale/edl_husky_full_baseline.pth", map_location=device, weights_only=False)
    base_edl.load_state_dict(base_ckpt["model_state_dict"])
    p_edl, pr_edl, u_edl = predict_clean(base_edl, x_te, device)
    m_edl = compute_clean_metrics(y_te_np, p_edl, pr_edl, u_edl, class_names)
    c_edl = profile_model_compute(base_edl, (1, 10, 100), device)
    print(f"  • Clean Baseline EDL (45.7K)          | Acc: {m_edl['accuracy']*100:.2f}% | Macro F1: {m_edl['macro_f1']:.4f} | ECE: {m_edl['ece']:.4f} | Brier: {m_edl['brier']:.4f} | U-Ratio: {m_edl['uncertainty_ratio']:.2f}x")

    # 2. Clean 3-CNN Deep Ensemble (load clean no-fault checkpoint `deep_ensemble_3cnn_full.pth`)
    ens = DeepEnsembleCNN(num_members=3, in_channels=10, num_classes=5).to(device)
    ens_ckpt = torch.load("checkpoints/full_scale/deep_ensemble_3cnn_full.pth", map_location=device, weights_only=False)
    ens.load_state_dict(ens_ckpt["model_state_dict"])
    p_ens, pr_ens, u_ens = predict_clean(ens, x_te, device)
    m_ens = compute_clean_metrics(y_te_np, p_ens, pr_ens, u_ens, class_names)
    c_ens = profile_model_compute(ens, (1, 10, 100), device)
    print(f"  • Clean 3-CNN Deep Ensemble (137K)    | Acc: {m_ens['accuracy']*100:.2f}% | Macro F1: {m_ens['macro_f1']:.4f} | ECE: {m_ens['ece']:.4f} | Brier: {m_ens['brier']:.4f} | U-Ratio: {m_ens['uncertainty_ratio']:.2f}x")

    # 3. Clean Iso-Param 45.7K 3-CNN Deep Ensemble
    ens_iso = DeepEnsembleCNN(num_members=3, in_channels=10, num_classes=5, hidden_dim=31, conv_channels=(17, 37, 75)).to(device)
    iso_ckpt = torch.load("checkpoints/full_scale/deep_ensemble_3cnn_iso45k_full.pth", map_location=device, weights_only=False)
    ens_iso.load_state_dict(iso_ckpt["model_state_dict"])
    p_iso, pr_iso, u_iso = predict_clean(ens_iso, x_te, device)
    m_iso = compute_clean_metrics(y_te_np, p_iso, pr_iso, u_iso, class_names)
    c_iso = profile_model_compute(ens_iso, (1, 10, 100), device)
    print(f"  • Clean 3-CNN Ensemble Iso-45.7K      | Acc: {m_iso['accuracy']*100:.2f}% | Macro F1: {m_iso['macro_f1']:.4f} | ECE: {m_iso['ece']:.4f} | Brier: {m_iso['brier']:.4f} | U-Ratio: {m_iso['uncertainty_ratio']:.2f}x")

    # 4. Clean Original BorealTC 2D Spectrogram CNN on the exact same 80/20 split
    spec_tr = compute_spectrogram_from_10ch_100hz(x_tr.numpy(), tw_steps=40, hop_steps=20, hamming=True)
    spec_te = compute_spectrogram_from_10ch_100hz(x_te.numpy(), tw_steps=40, hop_steps=20, hamming=True)
    spec_tr_t, spec_te_t = normalize_train_test_minmax(spec_tr, spec_te)
    cnn2d, t_2d = train_clean_borealtc_2dcnn(spec_tr_t, y_tr, max_epochs=35, batch_size=128, lr=5e-3, seed=21, device=device)
    p_2d, pr_2d, u_2d = predict_clean(cnn2d, spec_te_t, device)
    m_2d = compute_clean_metrics(y_te_np, p_2d, pr_2d, u_2d, class_names)
    c_2d = profile_model_compute(cnn2d, (1, 10, 21, 4), device)
    print(f"  • Clean BorealTC 2D-CNN (Spectrogram) | Acc: {m_2d['accuracy']*100:.2f}% | Macro F1: {m_2d['macro_f1']:.4f} | ECE: {m_2d['ece']:.4f} | Brier: {m_2d['brier']:.4f} | U-Ratio: {m_2d['uncertainty_ratio']:.2f}x (train={t_2d:.1f}s)")

    out = {
        "protocol": "Protocol A: Clean 80/20 Overlapping Sliding-Window Split (1.0s, 0.5s stride, 2,851 test)",
        "baseline_edl_45k": {"metrics": m_edl, "compute": c_edl},
        "deep_ensemble_137k": {"metrics": m_ens, "compute": c_ens},
        "deep_ensemble_iso45k": {"metrics": m_iso, "compute": c_iso},
        "borealtc_2d_cnn": {"metrics": m_2d, "compute": c_2d, "train_time_sec": round(t_2d, 2)},
    }
    with open(CACHE_DIR / "protocol_a.json", "w") as f:
        json.dump(out, f, indent=2)
    print("Saved Protocol A cache to metrics/indist_cache/protocol_a.json")


def run_protocol_b_model(model_kind: str, folds: List[int], device: torch.device):
    """
    Protocol B: Exact Original BorealTC Paper Protocol (LaRocque et al., IROS 2024):
    5-second non-overlapping blocks -> 5-fold CV -> 1.7s windows, class-balanced, ZERO faults.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    aug_train, aug_test, terrains = load_borealtc_official_folds()

    print(f"\n--- [PROTOCOL B | {model_kind}] Running Folds {folds} on Exact BorealTC 5-Fold Non-Overlapping Split ---")
    for k in folds:
        cache_file = CACHE_DIR / f"protocol_b_{model_kind}_fold{k}.npz"
        if cache_file.exists():
            print(f"  Fold {k}: cached at {cache_file}, skipping.")
            continue

        t0 = time.perf_counter()
        if model_kind == "borealtc_2d_cnn":
            x_tr_np, y_tr_np = compute_multichannel_spectrogram_from_borealtc_dict(aug_train[k], mw=1.7, tw=0.4, to=0.2, hamming=True)
            x_te_np, y_te_np = compute_multichannel_spectrogram_from_borealtc_dict(aug_test[k], mw=1.7, tw=0.4, to=0.2, hamming=True)
            x_tr_t, x_te_t = normalize_train_test_minmax(x_tr_np, x_te_np)
            y_tr_t = torch.from_numpy(y_tr_np)
            model, tr_sec = train_clean_borealtc_2dcnn(x_tr_t, y_tr_t, max_epochs=35, batch_size=128, lr=5e-3, seed=21 + k, device=device)
            preds, probs, unc = predict_clean(model, x_te_t, device)
            if k == 0:
                comp = profile_model_compute(model, (1, 10, 21, 7), device)
                with open(CACHE_DIR / f"compute_b_{model_kind}.json", "w") as f:
                    json.dump(comp, f, indent=2)
        else:
            x_tr_np, y_tr_np = align_borealtc_fold_to_1d_tensors(aug_train[k])
            x_te_np, y_te_np = align_borealtc_fold_to_1d_tensors(aug_test[k])
            x_tr_t, x_te_t = normalize_train_test_zscore(x_tr_np, x_te_np)
            y_tr_t = torch.from_numpy(y_tr_np)
            if model_kind == "baseline_edl":
                model, tr_sec = train_clean_baseline_edl(x_tr_t, y_tr_t, epochs=14, batch_size=256, lr=2.2e-3, seed=42 + k, device=device)
            elif model_kind == "deep_ensemble":
                model, tr_sec = train_clean_deep_ensemble(x_tr_t, y_tr_t, epochs=14, batch_size=256, lr=2.2e-3, num_members=3, device=device)
            else:
                raise ValueError(f"Unknown model_kind: {model_kind}")
            preds, probs, unc = predict_clean(model, x_te_t, device)
            if k == 0:
                comp = profile_model_compute(model, (1, 10, 170), device)
                with open(CACHE_DIR / f"compute_b_{model_kind}.json", "w") as f:
                    json.dump(comp, f, indent=2)

        acc_k = float(accuracy_score(y_te_np, preds))
        f1_k = float(f1_score(y_te_np, preds, average="macro", zero_division=0))
        ece_k = float(compute_ece(probs, y_te_np))
        np.savez(cache_file, y_true=y_te_np, y_pred=preds, probs=probs, uncertainty=unc, train_sec=tr_sec)
        print(f"  Fold {k} ({len(y_te_np)} test) | Acc: {acc_k*100:.2f}% | Macro F1: {f1_k:.4f} | ECE: {ece_k:.4f} | Time: {time.perf_counter()-t0:.1f}s")


def run_protocol_c_model(model_kind: str, folds: List[int], device: torch.device):
    """
    Protocol C: Strictest Real-World In-Distribution Check — 5-Fold Whole-Run Held-Out CV on `data/borealtc`.
    Every one of the 71 driving runs is assigned strictly to train OR test per fold (zero shared recordings).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    dataset = HuskyDataset(data_dir=BOREALTC_DIR, window_size=100, step_size=50, channels_first=True)
    x_all = np.stack([w[0].numpy() for w in dataset.windows], axis=0)  # (14253, 10, 100)
    y_all = np.array([w[1] for w in dataset.windows], dtype=np.int64)
    run_keys = np.array([f"{w[2]}__{w[3]}" for w in dataset.windows])

    # Build deterministic list of the 71 unique (terrain, run_id) recordings and stratify across 5 folds
    unique_runs = sorted(list(set(run_keys)))
    run_labels = [dataset.class_to_idx[rk.split("__")[0]] for rk in unique_runs]
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_splits = list(skf.split(unique_runs, run_labels))

    print(f"\n--- [PROTOCOL C | {model_kind}] Running Folds {folds} on 5-Fold Whole-Run Held-Out Split (71 Runs) ---")
    for k in folds:
        cache_file = CACHE_DIR / f"protocol_c_{model_kind}_fold{k}.npz"
        if cache_file.exists():
            print(f"  Fold {k}: cached at {cache_file}, skipping.")
            continue

        t0 = time.perf_counter()
        tr_run_idx, te_run_idx = fold_splits[k]
        te_runs = set(unique_runs[i] for i in te_run_idx)
        te_mask = np.array([rk in te_runs for rk in run_keys])
        tr_mask = ~te_mask

        x_tr_np, y_tr_np = x_all[tr_mask], y_all[tr_mask]
        x_te_np, y_te_np = x_all[te_mask], y_all[te_mask]

        if model_kind == "borealtc_2d_cnn":
            spec_tr = compute_spectrogram_from_10ch_100hz(x_tr_np, tw_steps=40, hop_steps=20, hamming=True)
            spec_te = compute_spectrogram_from_10ch_100hz(x_te_np, tw_steps=40, hop_steps=20, hamming=True)
            x_tr_t, x_te_t = normalize_train_test_minmax(spec_tr, spec_te)
            model, tr_sec = train_clean_borealtc_2dcnn(x_tr_t, torch.from_numpy(y_tr_np), max_epochs=35, batch_size=128, lr=5e-3, seed=21 + k, device=device)
        else:
            x_tr_t, x_te_t = normalize_train_test_zscore(x_tr_np, x_te_np)
            if model_kind == "baseline_edl":
                model, tr_sec = train_clean_baseline_edl(x_tr_t, torch.from_numpy(y_tr_np), epochs=16, batch_size=256, lr=2.0e-3, seed=42 + k, device=device)
            elif model_kind == "deep_ensemble":
                model, tr_sec = train_clean_deep_ensemble(x_tr_t, torch.from_numpy(y_tr_np), epochs=16, batch_size=256, lr=2.0e-3, num_members=3, device=device)
            else:
                raise ValueError(f"Unknown model_kind: {model_kind}")

        preds, probs, unc = predict_clean(model, x_te_t, device)
        acc_k = float(accuracy_score(y_te_np, preds))
        f1_k = float(f1_score(y_te_np, preds, average="macro", zero_division=0))
        ece_k = float(compute_ece(probs, y_te_np))
        np.savez(cache_file, y_true=y_te_np, y_pred=preds, probs=probs, uncertainty=unc, train_sec=tr_sec)
        print(f"  Fold {k} ({len(te_runs)} unseen runs, {len(y_te_np)} test win) | Acc: {acc_k*100:.2f}% | Macro F1: {f1_k:.4f} | ECE: {ece_k:.4f} | Time: {time.perf_counter()-t0:.1f}s")


# =============================================================================
# 4. FINAL AGGREGATION, PLOTTING & REPORTING
# =============================================================================

def load_5fold_aggregate(prefix: str, class_names: List[str]) -> Tuple[dict, List[dict], float]:
    yt_l, yp_l, pr_l, u_l = [], [], [], []
    per_fold = []
    tot_tr = 0.0
    for k in range(5):
        d = np.load(CACHE_DIR / f"{prefix}_fold{k}.npz")
        yt, yp, pr, u = d["y_true"], d["y_pred"], d["probs"], d["uncertainty"]
        tot_tr += float(d["train_sec"])
        yt_l.append(yt)
        yp_l.append(yp)
        pr_l.append(pr)
        u_l.append(u)
        per_fold.append({
            "fold": k + 1,
            "n_test": int(len(yt)),
            "accuracy": round(float(accuracy_score(yt, yp)), 4),
            "macro_f1": round(float(f1_score(yt, yp, average="macro", zero_division=0)), 4),
            "ece": round(float(compute_ece(pr, yt)), 4),
            "brier": round(float(compute_brier_score(pr, yt, len(class_names))), 4),
        })
    agg = compute_clean_metrics(
        np.concatenate(yt_l),
        np.concatenate(yp_l),
        np.concatenate(pr_l),
        np.concatenate(u_l),
        class_names,
    )
    agg["fold_accuracy_std"] = round(float(np.std([f["accuracy"] for f in per_fold])), 4)
    return agg, per_fold, round(tot_tr, 2)


def generate_comparison_plots(report: dict, class_names: List[str], output_path: str = "plots/indistribution/indistribution_baseline_comparison.png"):
    """Generates a 6-panel plain, high-clarity comparison figure for Clean In-Distribution Baselines."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))

    pa = report["protocol_a_sliding_window_80_20"]
    pb = report["protocol_b_original_borealtc_5fold"]
    pc = report["protocol_c_unseen_runs_5fold"]

    # (A) Accuracy Across All Three Clean In-Distribution Protocols (Leakage Impact!)
    ax = axes[0, 0]
    proto_labels = [
        "Protocol A\n(Overlapping 1s\n80/20 Split)",
        "Protocol B\n(Original BorealTC\n5s Blocks, 5-Fold)",
        "Protocol C\n(Unseen Whole\nRuns, 5-Fold)",
    ]
    x_p = np.arange(len(proto_labels))
    w = 0.25
    edl_accs = [
        pa["baseline_edl_45k"]["metrics"]["accuracy"] * 100,
        pb["baseline_edl_1dcnn"]["metrics"]["accuracy"] * 100,
        pc["baseline_edl_1dcnn"]["metrics"]["accuracy"] * 100,
    ]
    ens_accs = [
        pa["deep_ensemble_137k"]["metrics"]["accuracy"] * 100,
        pb["deep_ensemble_3cnn"]["metrics"]["accuracy"] * 100,
        pc["deep_ensemble_3cnn"]["metrics"]["accuracy"] * 100,
    ]
    orig_accs = [
        pa["borealtc_2d_cnn"]["metrics"]["accuracy"] * 100,
        pb["borealtc_2d_cnn_reproduced"]["metrics"]["accuracy"] * 100,
        pc["borealtc_2d_cnn"]["metrics"]["accuracy"] * 100,
    ]
    b1 = ax.bar(x_p - w, edl_accs, w, label="Baseline EDL (1D-CNN)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x_p, ens_accs, w, label="3-CNN Deep Ensemble (1D-CNN)", color="#ff7f0e", edgecolor="black")
    b3 = ax.bar(x_p + w, orig_accs, w, label="Original BorealTC 2D-CNN", color="#2ca02c", edgecolor="black")
    ax.axhline(pb["borealtc_2d_cnn_official_paper"]["metrics"]["accuracy"] * 100, color="crimson", linestyle="--", linewidth=1.6, label=f"Official Paper CNN ({pb['borealtc_2d_cnn_official_paper']['metrics']['accuracy']*100:.2f}%)")
    ax.set_title("(A) Clean In-Distribution Accuracy by Split Method (No Faults)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_p)
    ax.set_xticklabels(proto_labels, fontsize=9)
    ax.set_ylabel("Clean Test Accuracy (%)", fontsize=10)
    ax.set_ylim(65, 104)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower left", fontsize=8, frameon=True)
    for grp in [b1, b2, b3]:
        for rect in grp:
            h = rect.get_height()
            ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (B) Per-Terrain F1-Score on Exact Original BorealTC 5-Fold Protocol (17,954 Samples)
    ax = axes[0, 1]
    x_c = np.arange(len(class_names))
    w4 = 0.20
    f_edl = [pb["baseline_edl_1dcnn"]["metrics"]["per_class_f1"][c] * 100 for c in class_names]
    f_ens = [pb["deep_ensemble_3cnn"]["metrics"]["per_class_f1"][c] * 100 for c in class_names]
    f_2d_rep = [pb["borealtc_2d_cnn_reproduced"]["metrics"]["per_class_f1"][c] * 100 for c in class_names]
    f_2d_off = [pb["borealtc_2d_cnn_official_paper"]["metrics"]["per_class_f1"][c] * 100 for c in class_names]
    ax.bar(x_c - 1.5 * w4, f_edl, w4, label="Baseline EDL (1D-CNN)", color="#1f77b4", edgecolor="black")
    ax.bar(x_c - 0.5 * w4, f_ens, w4, label="3-CNN Ensemble (1D-CNN)", color="#ff7f0e", edgecolor="black")
    ax.bar(x_c + 0.5 * w4, f_2d_rep, w4, label="BorealTC 2D-CNN (Repro)", color="#2ca02c", edgecolor="black")
    ax.bar(x_c + 1.5 * w4, f_2d_off, w4, label="BorealTC 2D-CNN (Official)", color="#9467bd", edgecolor="black")
    ax.set_title("(B) Per-Terrain F1 on Exact BorealTC 5-Fold Split (17,954 Test)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_c)
    ax.set_xticklabels([c.replace("_", "\n").upper() for c in class_names], fontsize=9)
    ax.set_ylabel("F1-Score (%)", fontsize=10)
    ax.set_ylim(75, 103)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=8, frameon=True)

    # (C) In-Distribution Calibration: ECE & Brier Score on Exact BorealTC 5-Fold Split
    ax = axes[0, 2]
    m_keys = [
        ("Baseline EDL\n(1D-CNN)", pb["baseline_edl_1dcnn"]["metrics"]),
        ("3-CNN Ensemble\n(1D-CNN)", pb["deep_ensemble_3cnn"]["metrics"]),
        ("BorealTC 2D-CNN\n(Reproduced)", pb["borealtc_2d_cnn_reproduced"]["metrics"]),
        ("BorealTC 2D-CNN\n(Official Paper)", pb["borealtc_2d_cnn_official_paper"]["metrics"]),
    ]
    x_m = np.arange(len(m_keys))
    w2 = 0.34
    eces = [m["ece"] for _, m in m_keys]
    briers = [m["brier"] for _, m in m_keys]
    r1 = ax.bar(x_m - w2 / 2, eces, w2, label="Calibration Error (ECE) [Lower Better]", color="#d95f02", edgecolor="black")
    r2 = ax.bar(x_m + w2 / 2, briers, w2, label="Brier Score [Lower Better]", color="#7570b3", edgecolor="black")
    ax.set_title("(C) Clean In-Distribution Calibration (Exact BorealTC 5-Fold)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_m)
    ax.set_xticklabels([k for k, _ in m_keys], fontsize=8.5)
    ax.set_ylabel("Error Value (Lower is Better)", fontsize=10)
    ax.set_ylim(0, max(briers) * 1.25)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for grp in [r1, r2]:
        for rect in grp:
            h = rect.get_height()
            ax.annotate(f"{h:.4f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (D) Selective Prediction Curve (Accuracy vs % Retained Most-Confident Predictions, Protocol B)
    ax = axes[1, 0]
    ret_pcts = [100, 95, 90, 85, 80, 70]
    for lbl, m, col, mk, ls in [
        ("Baseline EDL (1D-CNN)", pb["baseline_edl_1dcnn"]["metrics"], "#1f77b4", "o", "-"),
        ("3-CNN Ensemble (1D-CNN)", pb["deep_ensemble_3cnn"]["metrics"], "#ff7f0e", "s", "--"),
        ("BorealTC 2D-CNN (Repro)", pb["borealtc_2d_cnn_reproduced"]["metrics"], "#2ca02c", "^", "-."),
        ("BorealTC 2D-CNN (Official)", pb["borealtc_2d_cnn_official_paper"]["metrics"], "#9467bd", "D", ":"),
    ]:
        ys = [m["selective_accuracy_by_retention_pct"][str(p)] * 100 for p in ret_pcts]
        ax.plot(ret_pcts, ys, marker=mk, linestyle=ls, linewidth=2.2, color=col, label=lbl)
    ax.invert_xaxis()
    ax.set_title("(D) Clean Selective Accuracy (Abstaining on Most Uncertain Cases)", fontweight="bold", fontsize=11.5)
    ax.set_xlabel("Percentage of Test Predictions Kept (%)", fontsize=10)
    ax.set_ylabel("Accuracy on Kept Predictions (%)", fontsize=10)
    ax.set_ylim(92, 100.5)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (E) Error Uncertainty Ratio (Wrong / Correct) Across Protocols B & C
    ax = axes[1, 1]
    labels_u = ["Baseline EDL\n(1D-CNN)", "3-CNN Ensemble\n(1D-CNN)", "BorealTC 2D-CNN\n(Repro)"]
    xu = np.arange(len(labels_u))
    pb_ur = [
        pb["baseline_edl_1dcnn"]["metrics"]["uncertainty_ratio"],
        pb["deep_ensemble_3cnn"]["metrics"]["uncertainty_ratio"],
        pb["borealtc_2d_cnn_reproduced"]["metrics"]["uncertainty_ratio"],
    ]
    pc_ur = [
        pc["baseline_edl_1dcnn"]["metrics"]["uncertainty_ratio"],
        pc["deep_ensemble_3cnn"]["metrics"]["uncertainty_ratio"],
        pc["borealtc_2d_cnn"]["metrics"]["uncertainty_ratio"],
    ]
    rb = ax.bar(xu - w2 / 2, pb_ur, w2, label="Protocol B (5s Non-Overlapping Blocks)", color="#1f77b4", edgecolor="black")
    rc = ax.bar(xu + w2 / 2, pc_ur, w2, label="Protocol C (Completely Unseen Runs)", color="#2ca02c", edgecolor="black")
    ax.set_title("(E) Uncertainty Separation on Mistakes (Wrong / Correct Ratio)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(xu)
    ax.set_xticklabels(labels_u, fontsize=9)
    ax.set_ylabel("Uncertainty Ratio (Higher = Better Error Flagging)", fontsize=10)
    ax.set_ylim(0, max(pb_ur + pc_ur) * 1.2)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for grp in [rb, rc]:
        for rect in grp:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}x", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (F) Compute Footprint Comparison on Exact BorealTC 1.7s Window
    ax = axes[1, 2]
    comp_labels = ["Parameters\n(Thousands)", "FLOPs / Win\n(MFLOPs)", "B=1 Latency\n(ms x 5)"]
    xc = np.arange(len(comp_labels))
    c_edl = pb["baseline_edl_1dcnn"]["compute"]
    c_ens = pb["deep_ensemble_3cnn"]["compute"]
    c_2d = pb["borealtc_2d_cnn_reproduced"]["compute"]
    v_edl = [c_edl["total_parameters"] / 1000.0, c_edl["mflops_per_window"], c_edl["b1_uq_mean_ms"] * 5.0]
    v_ens = [c_ens["total_parameters"] / 1000.0, c_ens["mflops_per_window"], c_ens["b1_uq_mean_ms"] * 5.0]
    v_2d = [c_2d["total_parameters"] / 1000.0, c_2d["mflops_per_window"], c_2d["b1_uq_mean_ms"] * 5.0]
    ax.bar(xc - w, v_edl, w, label="Baseline EDL (1D-CNN)", color="#1f77b4", edgecolor="black")
    ax.bar(xc, v_ens, w, label="3-CNN Ensemble (1D-CNN)", color="#ff7f0e", edgecolor="black")
    ax.bar(xc + w, v_2d, w, label="Original BorealTC 2D-CNN (Model Only)", color="#2ca02c", edgecolor="black")
    ax.set_title("(F) Compute Footprint on 1.7s BorealTC Window (Lower is Lighter)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(xc)
    ax.set_xticklabels(comp_labels, fontsize=9.5)
    ax.set_ylabel("Scaled Magnitude", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved clean in-distribution baseline comparison plot to: {output_path}")


def finalize_report():
    class_names = ["asphalt", "flooring", "ice", "sandy_loam", "snow"]

    with open(CACHE_DIR / "protocol_a.json", "r") as f:
        proto_a = json.load(f)

    # Load Official BorealTC Paper CNN predictions (`results_CNN_hamming_mw_1.7.npy`)
    off_raw = np.load("borealtc_results/husky/results_CNN_hamming_mw_1.7.npy", allow_pickle=True).item()
    y_t_off = np.asarray(off_raw["true"], dtype=np.int64)
    y_p_off = np.asarray(off_raw["pred"], dtype=np.int64)
    conf_off = np.asarray(off_raw["conf"], dtype=np.float64)
    ent_off = -np.sum(conf_off * np.log(conf_off + 1e-8), axis=1) / math.log(5)
    m_off = compute_clean_metrics(y_t_off, y_p_off, conf_off, ent_off, class_names)

    # Load Protocol B 5-fold aggregates
    b_edl_m, b_edl_f, b_edl_t = load_5fold_aggregate("protocol_b_baseline_edl", class_names)
    b_ens_m, b_ens_f, b_ens_t = load_5fold_aggregate("protocol_b_deep_ensemble", class_names)
    b_2d_m, b_2d_f, b_2d_t = load_5fold_aggregate("protocol_b_borealtc_2d_cnn", class_names)

    with open(CACHE_DIR / "compute_b_baseline_edl.json") as f:
        b_edl_c = json.load(f)
    with open(CACHE_DIR / "compute_b_deep_ensemble.json") as f:
        b_ens_c = json.load(f)
    with open(CACHE_DIR / "compute_b_borealtc_2d_cnn.json") as f:
        b_2d_c = json.load(f)

    # Load Protocol C 5-fold aggregates
    c_edl_m, c_edl_f, c_edl_t = load_5fold_aggregate("protocol_c_baseline_edl", class_names)
    c_ens_m, c_ens_f, c_ens_t = load_5fold_aggregate("protocol_c_deep_ensemble", class_names)
    c_2d_m, c_2d_f, c_2d_t = load_5fold_aggregate("protocol_c_borealtc_2d_cnn", class_names)

    report = {
        "dataset_verified": "ONLY data/borealtc (Clearpath Husky A200, 71 runs, 5 terrains). Vulpi dataset NOT used.",
        "faults_injected": False,
        "protocol_a_sliding_window_80_20": proto_a,
        "protocol_b_original_borealtc_5fold": {
            "protocol": "Exact Original BorealTC Paper Protocol (LaRocque et al., IROS 2024: 5s non-overlapping blocks, 5-fold CV, 1.7s windows, class-balanced, 17,954 test samples)",
            "borealtc_2d_cnn_official_paper": {"metrics": m_off, "compute": b_2d_c},
            "borealtc_2d_cnn_reproduced": {"metrics": b_2d_m, "per_fold": b_2d_f, "total_5fold_train_sec": b_2d_t, "compute": b_2d_c},
            "baseline_edl_1dcnn": {"metrics": b_edl_m, "per_fold": b_edl_f, "total_5fold_train_sec": b_edl_t, "compute": b_edl_c},
            "deep_ensemble_3cnn": {"metrics": b_ens_m, "per_fold": b_ens_f, "total_5fold_train_sec": b_ens_t, "compute": b_ens_c},
        },
        "protocol_c_unseen_runs_5fold": {
            "protocol": "Strictest Real-World In-Distribution Protocol (5-Fold Whole-Run Held-Out CV across 71 driving runs, 14,253 test windows, ZERO shared runs)",
            "baseline_edl_1dcnn": {"metrics": c_edl_m, "per_fold": c_edl_f, "total_5fold_train_sec": c_edl_t},
            "deep_ensemble_3cnn": {"metrics": c_ens_m, "per_fold": c_ens_f, "total_5fold_train_sec": c_ens_t},
            "borealtc_2d_cnn": {"metrics": c_2d_m, "per_fold": c_2d_f, "total_5fold_train_sec": c_2d_t},
        },
    }

    Path("metrics/indistribution").mkdir(parents=True, exist_ok=True)
    with open("metrics/indistribution/indistribution_baseline_comparison.json", "w") as f:
        json.dump(report, f, indent=2)

    rows = []
    entries = [
        ("Protocol A (80/20 Overlapping 1.0s)", "Baseline EDL 1D-CNN (45.7K)", proto_a["baseline_edl_45k"]["metrics"], proto_a["baseline_edl_45k"]["compute"]),
        ("Protocol A (80/20 Overlapping 1.0s)", "3-CNN Deep Ensemble (137K)", proto_a["deep_ensemble_137k"]["metrics"], proto_a["deep_ensemble_137k"]["compute"]),
        ("Protocol A (80/20 Overlapping 1.0s)", "3-CNN Deep Ensemble (Iso-45.7K)", proto_a["deep_ensemble_iso45k"]["metrics"], proto_a["deep_ensemble_iso45k"]["compute"]),
        ("Protocol A (80/20 Overlapping 1.0s)", "Original BorealTC 2D-CNN", proto_a["borealtc_2d_cnn"]["metrics"], proto_a["borealtc_2d_cnn"]["compute"]),
        ("Protocol B (Original BorealTC 5-Fold 1.7s)", "Baseline EDL 1D-CNN (45.7K)", b_edl_m, b_edl_c),
        ("Protocol B (Original BorealTC 5-Fold 1.7s)", "3-CNN Deep Ensemble (137K)", b_ens_m, b_ens_c),
        ("Protocol B (Original BorealTC 5-Fold 1.7s)", "Original BorealTC 2D-CNN (Repro)", b_2d_m, b_2d_c),
        ("Protocol B (Original BorealTC 5-Fold 1.7s)", "Original BorealTC 2D-CNN (Official Paper)", m_off, b_2d_c),
        ("Protocol C (Unseen Whole Runs 5-Fold 1.0s)", "Baseline EDL 1D-CNN (45.7K)", c_edl_m, proto_a["baseline_edl_45k"]["compute"]),
        ("Protocol C (Unseen Whole Runs 5-Fold 1.0s)", "3-CNN Deep Ensemble (137K)", c_ens_m, proto_a["deep_ensemble_137k"]["compute"]),
        ("Protocol C (Unseen Whole Runs 5-Fold 1.0s)", "Original BorealTC 2D-CNN", c_2d_m, proto_a["borealtc_2d_cnn"]["compute"]),
    ]

    print("\n" + "=" * 130)
    print("  CLEAN IN-DISTRIBUTION BASELINE COMPARISON (ZERO FAULTS INJECTED | BOREALTC DATASET ONLY)")
    print("=" * 130)
    print(
        f"{'Protocol':<42} | {'Model':<34} | {'Acc(%)':<7} | {'MacF1':<6} | {'ECE':<6} | {'Brier':<6} | {'U-Rat':<6} | {'@80%':<6}"
    )
    print("-" * 130)
    for proto_name, mod_name, m, c in entries:
        print(
            f"{proto_name:<42} | {mod_name:<34} | {m['accuracy']*100:>6.2f}% | {m['macro_f1']:<6.4f} | "
            f"{m['ece']:<6.4f} | {m['brier']:<6.4f} | {m['uncertainty_ratio']:>5.2f}x | "
            f"{m['selective_accuracy_by_retention_pct']['80']*100:>5.1f}%"
        )
        rows.append({
            "protocol": proto_name,
            "model": mod_name,
            "test_samples": m["num_test_samples"],
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "weighted_f1": m["weighted_f1"],
            "ece": m["ece"],
            "brier": m["brier"],
            "mean_uncertainty": m["mean_uncertainty"],
            "uncertainty_correct": m["uncertainty_correct"],
            "uncertainty_wrong": m["uncertainty_wrong"],
            "uncertainty_ratio": m["uncertainty_ratio"],
            "selective_acc_90pct": m["selective_accuracy_by_retention_pct"]["90"],
            "selective_acc_80pct": m["selective_accuracy_by_retention_pct"]["80"],
            "params": c["total_parameters"],
            "mflops": c["mflops_per_window"],
            "b1_uq_ms": c["b1_uq_mean_ms"],
        })
    print("=" * 130)

    pd.DataFrame(rows).to_csv("metrics/indistribution/indistribution_baseline_summary.csv", index=False)
    print("Saved JSON: metrics/indistribution/indistribution_baseline_comparison.json")
    print("Saved CSV : metrics/indistribution/indistribution_baseline_summary.csv")

    generate_comparison_plots(report, class_names)


def main():
    parser = argparse.ArgumentParser(description="Clean In-Distribution Baseline Comparison on BorealTC ONLY")
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=["protocol_a", "protocol_b", "protocol_c", "finalize"],
    )
    parser.add_argument(
        "--model",
        type=str,
        default="baseline_edl",
        choices=["baseline_edl", "deep_ensemble", "borealtc_2d_cnn"],
    )
    parser.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if args.stage == "protocol_a":
        run_protocol_a(device)
    elif args.stage == "protocol_b":
        run_protocol_b_model(args.model, args.folds, device)
    elif args.stage == "protocol_c":
        run_protocol_c_model(args.model, args.folds, device)
    elif args.stage == "finalize":
        finalize_report()


if __name__ == "__main__":
    main()
