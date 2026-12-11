#!/usr/bin/env python3
"""
Standalone BorealTC-Only 2D-CNN Validation Script.

Reproduces the 2D Convolutional Neural Network (CNNTerrain) evaluation from:
    LaRocque et al., "Proprioception Is All You Need: Terrain Classification
    for Boreal Forests", IEEE/RSJ International Conference on Intelligent
    Robots and Systems (IROS), 2024.
    (Building upon the proprioceptive spectrogram CNN methodology of
    Vulpi et al., Journal of Terramechanics, 2021.)

Strict Design Rules:
    1. Strictly BorealTC-only: asserts ``data/borealtc/`` exists and
       ``data/vulpi/`` does NOT exist; excludes ``MIXED``.
    2. Zero edits to upstream ``utils/``: imports ``utils.preprocessing`` and
       ``utils.frequency`` directly, applying an in-memory float64 cast shim on
       ``utils.frequency.DFT`` for NumPy 2.x compatibility without changing any
       mathematical operation.
    3. Exact pure-PyTorch ``CNNTerrain`` (26,631 trainable parameters) matching
       ``utils/models.py:295-415``, avoiding uninstalled CUDA/Lightning
       packages (``mamba_ssm``, ``lightning``, ``torchmetrics``, ``einops``,
       ``pipeline``).
    4. Genuine 5-fold cross-validation for BOTH 1.7 s Hamming and 1.7 s
       non-Hamming variants, compared directly against the official files read
       from disk (``metrics/husky/CNN-1700-*.dat`` and
       ``results/husky/results_CNN_*_mw_1.7.npy``).
"""

from __future__ import annotations

import argparse
import copy
import csv
from datetime import datetime, timezone
import gc
import json
import math
import os
from pathlib import Path
import platform
import random
import sys
import time
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.preprocessing import label_binarize
import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure repository root is importable regardless of working directory
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils import frequency, preprocessing  # noqa: E402
from utils.constants import ch_cols  # noqa: E402

# ---------------------------------------------------------------------------
# Constants matching original cnn_train.py (commit 0146dcd)
# ---------------------------------------------------------------------------
EXPECTED_TERRAINS = ["ASPHALT", "FLOORING", "ICE", "SANDY_LOAM", "SNOW"]
TERRAIN_SHORT = {
    "ASPHALT": "ASP",
    "FLOORING": "FLO",
    "ICE": "ICE",
    "SANDY_LOAM": "SAN",
    "SNOW": "SNO",
}
TERRAIN_DISPLAY = ["Asphalt", "Flooring", "Ice", "Sandy Loam", "Snow"]

EXPECTED_TOTAL_TEST_WINDOWS = 17954
EXPECTED_CLASS_COUNTS = [3663, 3384, 3600, 3654, 3653]
EXPECTED_MODEL_PARAMS = 26631

RANDOM_STATE = 21
N_FOLDS = 5
PART_WINDOW = 5  # seconds, non-overlapping partitions
MOVING_WINDOW = 1.7  # seconds
STRIDE = 0.1  # seconds
HOMOGENEOUS_AUGMENTATION = True

TIME_WINDOW = 0.4  # seconds
TIME_OVERLAP = 0.2  # seconds
FILTER_SIZE = (3, 3)
NUM_FILTERS = 32  # 16 * 2

VALID_PERC = 0.1
INIT_LEARN_RATE = 0.005
LEARN_DROP_FACTOR = 0.1
MAX_EPOCHS = 150
MINIBATCH_SIZE = 10
VALID_PATIENCE = 8
REDUCE_LR_PATIENCE = 4
GRADIENT_THRESHOLD = 6.0
DROPOUT = 0.0

SENSOR_COLUMNS = {
    "imu": {
        "wx": True,
        "wy": True,
        "wz": True,
        "ax": True,
        "ay": True,
        "az": True,
    },
    "pro": {
        "velL": True,
        "velR": True,
        "curL": True,
        "curR": True,
    },
}

VARIANT_SPECS = {
    "hamming": {
        "label": "1.7s Hamming",
        "hamming": True,
        "official_dat": Path("metrics/husky/CNN-1700-hamming.dat"),
        "official_npy": Path("results/husky/results_CNN_hamming_mw_1.7.npy"),
        "reproduced_dat": Path("validation/metrics/cnn_1700_hamming_reproduced.dat"),
    },
    "nohamming": {
        "label": "1.7s Non-Hamming",
        "hamming": False,
        "official_dat": Path("metrics/husky/CNN-1700-nohamming.dat"),
        "official_npy": Path("results/husky/results_CNN_nohamming_mw_1.7.npy"),
        "reproduced_dat": Path("validation/metrics/cnn_1700_nohamming_reproduced.dat"),
    },
}


# ---------------------------------------------------------------------------
# 1. Strict BorealTC-Only Guard & NumPy 2.x Compatibility Shim
# ---------------------------------------------------------------------------
def enforce_borealtc_only_guard(repo_root: Path) -> Path:
    """Hard-enforce that ONLY data/borealtc/ exists and data/vulpi/ is absent."""
    env_dataset = os.environ.get("DATASET", "").strip().lower()
    if env_dataset not in {"", "husky", "borealtc"}:
        raise ValueError(
            f"Forbidden or unsupported DATASET environment variable '{env_dataset}'. "
            "This validation script is strictly limited to BorealTC "
            "('husky', 'borealtc', or unset); 'vulpi', 'combined', and any other "
            "dataset names are rejected."
        )

    data_dir = repo_root / "data"
    borealtc_dir = data_dir / "borealtc"
    vulpi_dir = data_dir / "vulpi"

    if "vulpi" in str(borealtc_dir).lower():
        raise ValueError(
            f"Forbidden dataset reference ('vulpi') detected in path: {borealtc_dir}. "
            "This validation script is strictly limited to BorealTC (data/borealtc/)."
        )
    if vulpi_dir.exists() or vulpi_dir.is_symlink():
        raise RuntimeError(
            f"Forbidden dataset directory or symlink detected at {vulpi_dir}. "
            "Remove data/vulpi/ before running BorealTC-only validation."
        )
    if data_dir.is_dir():
        for entry in sorted(data_dir.iterdir(), key=lambda p: p.name):
            if "vulpi" in entry.name.lower():
                raise RuntimeError(
                    f"Forbidden Vulpi entry detected under {data_dir}: {entry}. "
                    "Only BorealTC data (data/borealtc/) is permitted."
                )

    if not borealtc_dir.is_dir():
        raise FileNotFoundError(
            f"Required BorealTC dataset directory not found: {borealtc_dir}"
        )

    for entry in sorted(borealtc_dir.iterdir(), key=lambda p: p.name):
        if "vulpi" in entry.name.lower():
            raise RuntimeError(
                f"Forbidden Vulpi entry detected inside {borealtc_dir}: {entry}. "
                "This validation script is strictly limited to BorealTC."
            )

    present_subdirs = sorted([p.name for p in borealtc_dir.iterdir() if p.is_dir()])
    for terrain in EXPECTED_TERRAINS:
        if terrain not in present_subdirs:
            raise FileNotFoundError(
                f"Expected terrain folder '{terrain}' missing under {borealtc_dir}"
            )

    print(
        f"[GUARD OK] BorealTC directory verified: {borealtc_dir} "
        f"(subfolders on disk: {present_subdirs})",
        flush=True,
    )
    print(
        f"[GUARD OK] Confirmed {vulpi_dir} does NOT exist (strict BorealTC-only scope).",
        flush=True,
    )
    return borealtc_dir


def install_numpy2_dft_shim() -> None:
    """Wrap utils.frequency.DFT in memory so NumPy 2.x accepts float64 arrays.

    In upstream utils/preprocessing.py, partition_data stacks string, integer,
    and float columns into an object-dtype NumPy array. NumPy 1.26 implicitly
    coerced object arrays inside np.fft.fft, whereas NumPy 2.x enforces safe
    casting and raises TypeError. Casting ``signal`` to ``np.float64`` preserves
    identical math while leaving ``utils/frequency.py`` completely untouched.
    """
    if getattr(frequency.DFT, "_borealtc_float64_shim", False):
        return

    orig_dft = frequency.DFT

    def _float64_safe_dft(
        signal: np.ndarray,
        sampling_freq: float,
        hamming: bool = False,
    ):
        signal_f64 = np.asarray(signal, dtype=np.float64)
        return orig_dft(signal_f64, sampling_freq, hamming=hamming)

    _float64_safe_dft._borealtc_float64_shim = True  # type: ignore[attr-defined]
    frequency.DFT = _float64_safe_dft
    print(
        "[SHIM OK] Installed in-memory float64 cast wrapper on utils.frequency.DFT "
        "(utils/ files remain 100% unmodified).",
        flush=True,
    )


# ---------------------------------------------------------------------------
# 2. Exact Pure-PyTorch CNNTerrain Architecture (utils/models.py:295-415)
# ---------------------------------------------------------------------------
class CNNTerrain(nn.Module):
    """Exact pure-PyTorch replica of BorealTC's CNNTerrain (26,631 parameters)."""

    def __init__(
        self,
        in_size: int = 10,
        num_filters: int = NUM_FILTERS,
        filter_size: tuple[int, int] = FILTER_SIZE,
        num_classes: int = 5,
        n_wind: int = 7,
        n_freq: int = 21,
        dropout: float = DROPOUT,
    ) -> None:
        super().__init__()
        self.in_size = in_size
        self.num_filters = num_filters
        self.filter_size = filter_size
        self.num_classes = num_classes
        self.n_wind = n_wind
        self.n_freq = n_freq
        self.dropout = dropout

        self.in_layer = nn.Conv2d(in_size, in_size, kernel_size=1)
        self.bn1 = nn.BatchNorm2d(in_size)
        self.drop1 = nn.Dropout2d(p=dropout)
        self.conv2d1 = nn.Conv2d(
            in_size, num_filters, kernel_size=filter_size, padding="same"
        )
        self.bn2 = nn.BatchNorm2d(num_filters)
        self.drop2 = nn.Dropout2d(p=dropout)
        self.flatten = nn.Flatten()
        self.fc = nn.Linear(num_filters * self.n_wind * self.n_freq, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = self.in_layer(x)
        x = self.bn1(x)
        x = F.relu(x)
        x = self.drop1(x)
        x = self.conv2d1(x)
        x = self.bn2(x)
        x = F.relu(x)
        x = self.drop2(x)
        embed = self.flatten(x)
        logits = self.fc(embed)
        return logits, embed


def seed_everything(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch identically to L.seed_everything."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


# ---------------------------------------------------------------------------
# 3. Official Reference Loading & BorealTC Metric Calculations
# ---------------------------------------------------------------------------
def parse_dat_file(dat_path: Path) -> dict[str, float]:
    """Parse a BorealTC compile_metrics.py .dat file from disk."""
    if not dat_path.is_file():
        raise FileNotFoundError(f"Official .dat file not found: {dat_path}")
    parsed: dict[str, float] = {}
    for line in dat_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "=" not in line:
            continue
        key, val = line.split("=", 1)
        parsed[key.strip()] = float(val.strip())
    return parsed


def compute_borealtc_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    conf: np.ndarray,
) -> dict[str, Any]:
    """Compute exact BorealTC metrics plus proper 5-class softmax macro-AP."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    conf = np.asarray(conf, dtype=np.float64)

    class_ids = list(range(len(EXPECTED_TERRAINS)))
    acc = float(accuracy_score(y_true, y_pred) * 100.0)
    prec = precision_score(y_true, y_pred, labels=class_ids, average=None) * 100.0
    reca = recall_score(y_true, y_pred, labels=class_ids, average=None) * 100.0
    f1 = f1_score(y_true, y_pred, labels=class_ids, average=None) * 100.0

    # Legacy compile_metrics.py:71-75 formula (scikit-learn 1.4.0 evaluated
    # class-0 binary AP against raw integer predictions y_pred; scikit-learn
    # 1.9.1 rejects (N, 1) multiclass inputs, so we compute the exact
    # equivalent binary class-0 AP explicitly for .dat schema parity).
    ap_legacy = float(
        average_precision_score((y_true == 0).astype(np.int64), y_pred) * 100.0
    )

    # Proper 5-class macro Average Precision using softmax probabilities
    y_true_bin = label_binarize(y_true, classes=class_ids)
    ap_per_class = (
        average_precision_score(y_true_bin, conf, average=None) * 100.0
    )
    macro_ap = float(np.mean(ap_per_class))

    cm_raw = confusion_matrix(y_true, y_pred, labels=class_ids)
    cm_norm_pct = (
        cm_raw.astype(np.float64) / cm_raw.sum(axis=1, keepdims=True)
    ) * 100.0

    per_terrain: dict[str, dict[str, float]] = {}
    for idx, terr in enumerate(EXPECTED_TERRAINS):
        per_terrain[terr] = {
            "short": TERRAIN_SHORT[terr],
            "support": int(cm_raw[idx].sum()),
            "precision_pct": round(float(prec[idx]), 4),
            "recall_pct": round(float(reca[idx]), 4),
            "f1_pct": round(float(f1[idx]), 4),
            "ap_softmax_pct": round(float(ap_per_class[idx]), 4),
        }

    return {
        "num_samples": int(len(y_true)),
        "class_counts": [int(cm_raw[i].sum()) for i in class_ids],
        "acc_pct": round(acc, 4),
        "macro_precision_pct": round(float(np.mean(prec)), 4),
        "macro_recall_pct": round(float(np.mean(reca)), 4),
        "macro_f1_pct": round(float(np.mean(f1)), 4),
        "ap_legacy_pct": round(ap_legacy, 4),
        "macro_ap_softmax_pct": round(macro_ap, 4),
        "per_terrain": per_terrain,
        "confusion_matrix_raw": cm_raw.tolist(),
        "confusion_matrix_row_norm_pct": np.round(cm_norm_pct, 4).tolist(),
    }


def load_official_reference(
    repo_root: Path, variant_key: str
) -> tuple[dict[str, float], dict[str, Any]]:
    """Read official .dat and .npy files directly from disk and verify agreement."""
    spec = VARIANT_SPECS[variant_key]
    dat_path = repo_root / spec["official_dat"]
    npy_path = repo_root / spec["official_npy"]

    if not npy_path.is_file():
        raise FileNotFoundError(f"Official .npy file not found: {npy_path}")

    dat_values = parse_dat_file(dat_path)
    npy_data = np.load(npy_path, allow_pickle=True).item()

    terrains_clean = [t for t in npy_data["terrains"] if t != "MIXED"]
    if terrains_clean != EXPECTED_TERRAINS:
        raise AssertionError(
            f"Unexpected terrains in {npy_path}: {terrains_clean} != {EXPECTED_TERRAINS}"
        )

    y_true = np.asarray(npy_data["true"], dtype=np.int64)
    y_pred = np.asarray(npy_data["pred"], dtype=np.int64)
    conf = np.asarray(npy_data["conf"], dtype=np.float64)

    metrics = compute_borealtc_metrics(y_true, y_pred, conf)
    metrics["official_dat_path"] = str(spec["official_dat"])
    metrics["official_npy_path"] = str(spec["official_npy"])
    metrics["official_ftime_count"] = int(len(npy_data["ftime"]))
    metrics["official_ptime_count"] = int(len(npy_data["ptime"]))

    # Cross-check recomputed .npy metrics against the published .dat file on disk
    assert abs(round(metrics["acc_pct"], 2) - dat_values["acc"]) <= 0.01, (
        f"Official .npy vs .dat acc mismatch for {variant_key}: "
        f"{metrics['acc_pct']:.2f} vs {dat_values['acc']:.2f}"
    )
    assert abs(round(metrics["ap_legacy_pct"], 2) - dat_values["ap"]) <= 0.01, (
        f"Official .npy vs .dat legacy ap mismatch for {variant_key}: "
        f"{metrics['ap_legacy_pct']:.2f} vs {dat_values['ap']:.2f}"
    )
    for terr in EXPECTED_TERRAINS:
        short = TERRAIN_SHORT[terr]
        t_m = metrics["per_terrain"][terr]
        assert abs(round(t_m["precision_pct"], 2) - dat_values[f"p-{short}"]) <= 0.01
        assert abs(round(t_m["recall_pct"], 2) - dat_values[f"r-{short}"]) <= 0.01
        assert abs(round(t_m["f1_pct"], 2) - dat_values[f"f-{short}"]) <= 0.01

    return dat_values, metrics


def write_dat_file(out_path: Path, metrics: dict[str, Any]) -> None:
    """Write reproduced metrics in exact compile_metrics.py plain-text format."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"acc = {metrics['acc_pct']:.2f}",
        f"ap = {metrics['ap_legacy_pct']:.2f}",
    ]
    for terr in EXPECTED_TERRAINS:
        short = TERRAIN_SHORT[terr]
        t_m = metrics["per_terrain"][terr]
        lines.append(f"p-{short} = {t_m['precision_pct']:.2f}")
        lines.append(f"r-{short} = {t_m['recall_pct']:.2f}")
        lines.append(f"f-{short} = {t_m['f1_pct']:.2f}")
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# ---------------------------------------------------------------------------
# 4. Spectrogram Timing, Normalization, Training & Inference Engine
# ---------------------------------------------------------------------------
def normalize_mcs_to_tensor(
    mcs_fold: dict[str, np.ndarray],
    mins: np.ndarray,
    maxs: np.ndarray,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply NormalizeMCS((x - mins)/(maxs - mins + 1e-6)) and NHWC->NCHW float32."""
    data = mcs_fold["data"]  # shape: (N, n_freq=21, n_wind=7, C=10)
    normed = (data - mins[None, None, None, :]) / (
        maxs[None, None, None, :] - mins[None, None, None, :] + 1e-6
    )
    # Transpose (N, n_freq, n_wind, C) -> (N, C, n_freq, n_wind), matching utils/models.py:1027
    nchw = np.transpose(normed, (0, 3, 1, 2)).astype(np.float32, copy=False)
    labels = mcs_fold["label"].astype(np.int64)
    return torch.from_numpy(np.ascontiguousarray(nchw)), torch.from_numpy(labels)


def measure_single_window_ftime(
    aug_test_fold0: dict[str, np.ndarray],
    summary: pd.DataFrame,
    hamming: bool,
    n_samples: int = 200,
) -> dict[str, float]:
    """Measure genuine single-window CPU spectrogram extraction latency (ms/window)."""
    n_total = aug_test_fold0["imu"].shape[0]
    n_bench = min(n_samples, n_total)
    sample_indices = np.linspace(0, n_total - 1, n_bench, dtype=int)

    # Warmup 5 calls
    for idx in sample_indices[:5]:
        single_cell = {
            sens: arr[idx : idx + 1] for sens, arr in aug_test_fold0.items()
        }
        frequency.multichannel_spectrogram(
            single_cell, summary, MOVING_WINDOW, TIME_WINDOW, TIME_OVERLAP, hamming
        )

    times_ms: list[float] = []
    for idx in sample_indices:
        single_cell = {
            sens: arr[idx : idx + 1] for sens, arr in aug_test_fold0.items()
        }
        t0 = time.perf_counter()
        frequency.multichannel_spectrogram(
            single_cell, summary, MOVING_WINDOW, TIME_WINDOW, TIME_OVERLAP, hamming
        )
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr_ms = np.asarray(times_ms, dtype=np.float64)
    return {
        "n_windows": int(n_bench),
        "mean_ms": round(float(arr_ms.mean()), 4),
        "std_ms": round(float(arr_ms.std()), 4),
        "median_ms": round(float(np.median(arr_ms)), 4),
        "p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
    }


def measure_inference_ptime(
    model: CNNTerrain,
    x_test: torch.Tensor,
    n_single: int = 500,
    batch_size: int = MINIBATCH_SIZE,
) -> dict[str, float]:
    """Measure genuine CPU CNN forward-pass latency (single-window batch=1 & batched)."""
    model.eval()
    n_single_use = min(n_single, x_test.shape[0])

    # Single-window (batch=1) latency
    with torch.no_grad():
        for i in range(min(20, n_single_use)):
            _ = model(x_test[i : i + 1])

        single_times_ms: list[float] = []
        for i in range(n_single_use):
            inp = x_test[i : i + 1]
            t0 = time.perf_counter()
            logits, _ = model(inp)
            _ = F.softmax(logits, dim=1)
            single_times_ms.append((time.perf_counter() - t0) * 1000.0)

        # Batched latency across the entire test fold
        t_batch_start = time.perf_counter()
        for start in range(0, x_test.shape[0], batch_size):
            logits, _ = model(x_test[start : start + batch_size])
            _ = F.softmax(logits, dim=1)
        batch_total_ms = (time.perf_counter() - t_batch_start) * 1000.0

    arr_ms = np.asarray(single_times_ms, dtype=np.float64)
    return {
        "single_window_n": int(n_single_use),
        "single_window_mean_ms": round(float(arr_ms.mean()), 4),
        "single_window_std_ms": round(float(arr_ms.std()), 4),
        "single_window_median_ms": round(float(np.median(arr_ms)), 4),
        "single_window_p95_ms": round(float(np.percentile(arr_ms, 95)), 4),
        "batched_n": int(x_test.shape[0]),
        "batched_batch_size": int(batch_size),
        "batched_mean_ms_per_window": round(batch_total_ms / x_test.shape[0], 4),
    }


def train_and_evaluate_fold(
    fold_idx: int,
    variant_key: str,
    train_mcs: dict[str, np.ndarray],
    test_mcs: dict[str, np.ndarray],
    mins: np.ndarray,
    maxs: np.ndarray,
    max_epochs: int = MAX_EPOCHS,
) -> dict[str, Any]:
    """Train exact CNNTerrain on one fold and evaluate on the held-out test fold."""
    fold_t0 = time.perf_counter()
    seed_everything(RANDOM_STATE)

    x_train_full, y_train_full = normalize_mcs_to_tensor(train_mcs, mins, maxs)
    x_test, y_test = normalize_mcs_to_tensor(test_mcs, mins, maxs)

    n_total = x_train_full.shape[0]
    n_train = int(math.ceil(n_total * (1.0 - VALID_PERC)))
    n_val = int(math.floor(n_total * VALID_PERC))
    assert n_train + n_val == n_total, f"Split mismatch: {n_train}+{n_val} != {n_total}"

    perm = torch.randperm(n_total)
    train_idx = perm[:n_train]
    val_idx = perm[n_train:]

    x_train, y_train = x_train_full[train_idx], y_train_full[train_idx]
    x_val, y_val = x_train_full[val_idx], y_train_full[val_idx]

    _, in_size, n_freq, n_wind = x_train.shape
    model = CNNTerrain(
        in_size=in_size,
        num_filters=NUM_FILTERS,
        filter_size=FILTER_SIZE,
        num_classes=len(EXPECTED_TERRAINS),
        n_wind=n_wind,
        n_freq=n_freq,
        dropout=DROPOUT,
    )
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_params == EXPECTED_MODEL_PARAMS, (
        f"Parameter count mismatch: got {n_params}, expected {EXPECTED_MODEL_PARAMS}"
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=INIT_LEARN_RATE)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=LEARN_DROP_FACTOR,
        patience=REDUCE_LR_PATIENCE,
    )

    best_val_loss = float("inf")
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    epochs_no_improve = 0
    stopped_epoch = max_epochs
    final_val_loss = float("inf")

    print(
        f"  [{variant_key}] Fold {fold_idx + 1}/{N_FOLDS}: "
        f"train={n_train}, val={n_val}, test={x_test.shape[0]}, "
        f"input_shape=({in_size},{n_freq},{n_wind}), params={n_params}",
        flush=True,
    )

    for epoch in range(1, max_epochs + 1):
        model.train()
        order = torch.randperm(n_train)
        train_loss_sum = 0.0
        for start in range(0, n_train, MINIBATCH_SIZE):
            idx_b = order[start : start + MINIBATCH_SIZE]
            xb = x_train[idx_b]
            yb = y_train[idx_b]

            optimizer.zero_grad(set_to_none=True)
            logits, _ = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), max_norm=GRADIENT_THRESHOLD
            )
            optimizer.step()
            train_loss_sum += float(loss.item()) * xb.shape[0]
        train_loss = train_loss_sum / n_train

        model.eval()
        val_loss_sum = 0.0
        val_correct = 0
        with torch.no_grad():
            for start in range(0, n_val, MINIBATCH_SIZE):
                xb = x_val[start : start + MINIBATCH_SIZE]
                yb = y_val[start : start + MINIBATCH_SIZE]
                logits, _ = model(xb)
                loss = criterion(logits, yb)
                val_loss_sum += float(loss.item()) * xb.shape[0]
                val_correct += int((logits.argmax(dim=1) == yb).sum().item())

        val_loss = val_loss_sum / n_val
        val_acc = (val_correct / n_val) * 100.0
        final_val_loss = val_loss
        current_lr = optimizer.param_groups[0]["lr"]

        scheduler.step(val_loss)

        improved = val_loss < best_val_loss
        if improved:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if epoch == 1 or epoch % 5 == 0 or epochs_no_improve >= VALID_PATIENCE:
            print(
                f"    Fold {fold_idx + 1} Epoch {epoch:03d}/{max_epochs} | "
                f"train_loss={train_loss:.4f} | val_loss={val_loss:.4f} | "
                f"val_acc={val_acc:.2f}% | lr={current_lr:.1e} | "
                f"best_ep={best_epoch:03d} ({best_val_loss:.4f})",
                flush=True,
            )

        if epochs_no_improve >= VALID_PATIENCE:
            stopped_epoch = epoch
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    # Evaluate on held-out test fold
    preds_list: list[np.ndarray] = []
    confs_list: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, x_test.shape[0], MINIBATCH_SIZE):
            xb = x_test[start : start + MINIBATCH_SIZE]
            logits, _ = model(xb)
            probs = F.softmax(logits, dim=1)
            preds_list.append(logits.argmax(dim=1).numpy())
            confs_list.append(probs.numpy())

    y_pred = np.concatenate(preds_list, axis=0).astype(np.int64)
    conf = np.concatenate(confs_list, axis=0).astype(np.float32)
    y_true = y_test.numpy().astype(np.int64)
    fold_acc = float(accuracy_score(y_true, y_pred) * 100.0)
    fold_wall_s = time.perf_counter() - fold_t0

    ptime_info = None
    if fold_idx == 0:
        ptime_info = measure_inference_ptime(model, x_test)

    print(
        f"  [{variant_key}] Fold {fold_idx + 1} DONE: "
        f"test_acc={fold_acc:.2f}% | best_epoch={best_epoch} | "
        f"stopped_epoch={stopped_epoch} | best_val_loss={best_val_loss:.4f} | "
        f"wall={fold_wall_s:.1f}s",
        flush=True,
    )

    return {
        "fold": fold_idx + 1,
        "n_train": n_train,
        "n_val": n_val,
        "n_test": int(len(y_true)),
        "test_acc_pct": round(fold_acc, 4),
        "best_epoch": int(best_epoch),
        "stopped_epoch": int(stopped_epoch),
        "best_val_loss": round(float(best_val_loss), 6),
        "final_val_loss": round(float(final_val_loss), 6),
        "final_lr": float(optimizer.param_groups[0]["lr"]),
        "wall_time_s": round(fold_wall_s, 2),
        "pred": y_pred,
        "true": y_true,
        "conf": conf,
        "ptime_info": ptime_info,
    }


def _load_or_build_variant_spectrograms(
    variant_key: str,
    use_hamming: bool,
    aug_train: list[dict[str, np.ndarray]] | None,
    aug_test: list[dict[str, np.ndarray]] | None,
    summary: pd.DataFrame | None,
    checkpoint_dir: Path | None,
) -> tuple[
    list[dict[str, np.ndarray]],
    list[dict[str, np.ndarray]],
    np.ndarray,
    np.ndarray,
    dict[str, Any],
]:
    """Compute (or reload from checkpoint_dir) 5-fold spectrograms, min/max, and ftime."""
    spec_meta_path = (
        checkpoint_dir / f"{variant_key}_spec_meta.json" if checkpoint_dir else None
    )
    spec_npz_path = (
        checkpoint_dir / f"{variant_key}_spec_data.npz" if checkpoint_dir else None
    )

    if (
        spec_meta_path is not None
        and spec_npz_path is not None
        and spec_meta_path.is_file()
        and spec_npz_path.is_file()
    ):
        spec_meta = json.loads(spec_meta_path.read_text(encoding="utf-8"))
        npz = np.load(spec_npz_path)
        train_mcs_folds = [
            {"data": npz[f"train_data_{k}"], "label": npz[f"train_label_{k}"]}
            for k in range(N_FOLDS)
        ]
        test_mcs_folds = [
            {"data": npz[f"test_data_{k}"], "label": npz[f"test_label_{k}"]}
            for k in range(N_FOLDS)
        ]
        mins = np.asarray(spec_meta["mins"], dtype=np.float64)
        maxs = np.asarray(spec_meta["maxs"], dtype=np.float64)
        print(
            f"  [SPECTROGRAM] Reloaded cached 5-fold spectrograms from {spec_npz_path.name}",
            flush=True,
        )
        return train_mcs_folds, test_mcs_folds, mins, maxs, spec_meta

    assert aug_train is not None and aug_test is not None and summary is not None

    # Spectrogram computation across all 5 folds (exact upstream call)
    t_spec0 = time.perf_counter()
    train_mcs_folds, test_mcs_folds = preprocessing.apply_multichannel_spectogram(
        aug_train,
        aug_test,
        summary,
        MOVING_WINDOW,
        TIME_WINDOW,
        TIME_OVERLAP,
        hamming=use_hamming,
    )
    spec_total_s = time.perf_counter() - t_spec0

    n_total_spec_windows = sum(f["data"].shape[0] for f in train_mcs_folds) + sum(
        f["data"].shape[0] for f in test_mcs_folds
    )
    bulk_ftime_ms = (spec_total_s * 1000.0) / n_total_spec_windows
    single_ftime = measure_single_window_ftime(aug_test[0], summary, use_hamming)
    print(
        f"  [SPECTROGRAM] Generated {n_total_spec_windows:,} windows in {spec_total_s:.2f}s "
        f"(shape={train_mcs_folds[0]['data'].shape[1:]} | "
        f"bulk={bulk_ftime_ms:.4f} ms/win | "
        f"single-window={single_ftime['mean_ms']:.4f} +/- {single_ftime['std_ms']:.4f} ms/win)",
        flush=True,
    )

    # Global channel-wise min-max normalization across all 5 train_mcs_folds
    # (exact equivalent of cnn_train.py:215-230 without einops)
    mins = np.stack(
        [
            train_mcs_folds[idx]["data"]
            .reshape(-1, train_mcs_folds[idx]["data"].shape[-1])
            .min(axis=0)
            for idx in range(N_FOLDS)
        ]
    ).min(axis=0)
    maxs = np.stack(
        [
            train_mcs_folds[idx]["data"]
            .reshape(-1, train_mcs_folds[idx]["data"].shape[-1])
            .max(axis=0)
            for idx in range(N_FOLDS)
        ]
    ).max(axis=0)

    spec_meta = {
        "mins": [float(x) for x in mins],
        "maxs": [float(x) for x in maxs],
        "spectrogram_all_5_folds_wall_s": round(spec_total_s, 2),
        "spectrogram_total_windows": int(n_total_spec_windows),
        "ftime_bulk_ms_per_window": round(bulk_ftime_ms, 4),
        "ftime_single_window": single_ftime,
    }

    if spec_meta_path is not None and spec_npz_path is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        for k in range(N_FOLDS):
            arrays[f"train_data_{k}"] = train_mcs_folds[k]["data"].astype(np.float64)
            arrays[f"train_label_{k}"] = train_mcs_folds[k]["label"].astype(np.int64)
            arrays[f"test_data_{k}"] = test_mcs_folds[k]["data"].astype(np.float64)
            arrays[f"test_label_{k}"] = test_mcs_folds[k]["label"].astype(np.int64)
        np.savez(spec_npz_path, **arrays)
        spec_meta_path.write_text(json.dumps(spec_meta, indent=2) + "\n", encoding="utf-8")

    return train_mcs_folds, test_mcs_folds, mins, maxs, spec_meta


def run_variant(
    variant_key: str,
    aug_train: list[dict[str, np.ndarray]] | None,
    aug_test: list[dict[str, np.ndarray]] | None,
    summary: pd.DataFrame | None,
    repo_root: Path,
    max_epochs: int = MAX_EPOCHS,
    checkpoint_dir: Path | None = None,
    fold_budget_remaining: int | None = None,
) -> tuple[dict[str, Any] | None, int]:
    """Run full 5-fold spectrogram generation, training, evaluation, and timing.

    Returns ``(variant_result_or_None_if_paused, folds_trained_this_call)``.
    """
    spec = VARIANT_SPECS[variant_key]
    use_hamming = spec["hamming"]

    print("\n" + "=" * 76, flush=True)
    print(f"RUNNING VARIANT: {spec['label']} (hamming={use_hamming})", flush=True)
    print("=" * 76, flush=True)

    # Load official benchmark from disk (no hardcoded values)
    official_dat, official_metrics = load_official_reference(repo_root, variant_key)
    print(
        f"  [OFFICIAL] Loaded {spec['official_dat']} & {spec['official_npy']}: "
        f"acc={official_metrics['acc_pct']:.2f}%, "
        f"macro_f1={official_metrics['macro_f1_pct']:.2f}%, "
        f"macro_ap={official_metrics['macro_ap_softmax_pct']:.2f}%",
        flush=True,
    )

    # Check which folds already exist in checkpoint_dir
    fold_outputs: list[dict[str, Any] | None] = [None] * N_FOLDS
    if checkpoint_dir is not None:
        for k in range(N_FOLDS):
            f_json = checkpoint_dir / f"{variant_key}_fold_{k + 1}.json"
            f_npz = checkpoint_dir / f"{variant_key}_fold_{k + 1}.npz"
            if f_json.is_file() and f_npz.is_file():
                meta = json.loads(f_json.read_text(encoding="utf-8"))
                arrs = np.load(f_npz)
                meta["pred"] = arrs["pred"]
                meta["true"] = arrs["true"]
                meta["conf"] = arrs["conf"]
                fold_outputs[k] = meta
                print(
                    f"  [{variant_key}] Fold {k + 1}/{N_FOLDS} RESTORED from checkpoint: "
                    f"test_acc={meta['test_acc_pct']:.2f}% | best_epoch={meta['best_epoch']}",
                    flush=True,
                )

    need_training = any(f is None for f in fold_outputs)
    spec_meta_path = (
        checkpoint_dir / f"{variant_key}_spec_meta.json" if checkpoint_dir else None
    )

    train_mcs_folds = None
    test_mcs_folds = None
    if need_training:
        (
            train_mcs_folds,
            test_mcs_folds,
            mins,
            maxs,
            spec_meta,
        ) = _load_or_build_variant_spectrograms(
            variant_key=variant_key,
            use_hamming=use_hamming,
            aug_train=aug_train,
            aug_test=aug_test,
            summary=summary,
            checkpoint_dir=checkpoint_dir,
        )
    else:
        assert spec_meta_path is not None and spec_meta_path.is_file()
        spec_meta = json.loads(spec_meta_path.read_text(encoding="utf-8"))
        mins = np.asarray(spec_meta["mins"], dtype=np.float64)
        maxs = np.asarray(spec_meta["maxs"], dtype=np.float64)

    folds_trained = 0
    for k in range(N_FOLDS):
        if fold_outputs[k] is not None:
            continue
        if fold_budget_remaining is not None and folds_trained >= fold_budget_remaining:
            print(
                f"  [CHECKPOINT PAUSE] Fold budget ({fold_budget_remaining}) reached "
                f"before {variant_key} Fold {k + 1}.",
                flush=True,
            )
            del train_mcs_folds, test_mcs_folds
            gc.collect()
            return None, folds_trained

        assert train_mcs_folds is not None and test_mcs_folds is not None
        fold_out = train_and_evaluate_fold(
            fold_idx=k,
            variant_key=variant_key,
            train_mcs=train_mcs_folds[k],
            test_mcs=test_mcs_folds[k],
            mins=mins,
            maxs=maxs,
            max_epochs=max_epochs,
        )
        fold_outputs[k] = fold_out
        folds_trained += 1

        if checkpoint_dir is not None:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            f_npz = checkpoint_dir / f"{variant_key}_fold_{k + 1}.npz"
            f_json = checkpoint_dir / f"{variant_key}_fold_{k + 1}.json"
            np.savez(
                f_npz,
                pred=fold_out["pred"],
                true=fold_out["true"],
                conf=fold_out["conf"],
            )
            meta_to_save = {
                key: val
                for key, val in fold_out.items()
                if key not in {"pred", "true", "conf"}
            }
            f_json.write_text(
                json.dumps(meta_to_save, indent=2) + "\n", encoding="utf-8"
            )

    completed_folds = [f for f in fold_outputs if f is not None]
    assert len(completed_folds) == N_FOLDS

    # Aggregate 5-fold predictions (matching cnn_train.py:243-245)
    all_pred = np.hstack([f["pred"] for f in completed_folds])
    all_true = np.hstack([f["true"] for f in completed_folds])
    all_conf = np.vstack([f["conf"] for f in completed_folds])

    assert len(all_true) == EXPECTED_TOTAL_TEST_WINDOWS, (
        f"Total test windows mismatch: {len(all_true)} != {EXPECTED_TOTAL_TEST_WINDOWS}"
    )

    reproduced_metrics = compute_borealtc_metrics(all_true, all_pred, all_conf)
    assert reproduced_metrics["class_counts"] == EXPECTED_CLASS_COUNTS, (
        f"Class count mismatch: {reproduced_metrics['class_counts']} != {EXPECTED_CLASS_COUNTS}"
    )

    fold_accs = [f["test_acc_pct"] for f in completed_folds]
    fold_summaries = [
        {k: v for k, v in f.items() if k not in {"pred", "true", "conf", "ptime_info"}}
        for f in completed_folds
    ]
    ptime_info = completed_folds[0]["ptime_info"]

    # Write exact .dat file
    repro_dat_path = repo_root / spec["reproduced_dat"]
    write_dat_file(repro_dat_path, reproduced_metrics)
    print(f"  [SAVED] {repro_dat_path}", flush=True)

    diff_acc = reproduced_metrics["acc_pct"] - official_metrics["acc_pct"]
    print(
        f"  [RESULT] {spec['label']}: "
        f"Reproduced acc={reproduced_metrics['acc_pct']:.2f}% vs "
        f"Official acc={official_metrics['acc_pct']:.2f}% "
        f"(diff={diff_acc:+.2f} pp) | "
        f"Fold mean={np.mean(fold_accs):.2f}% +/- {np.std(fold_accs):.2f}%",
        flush=True,
    )

    # Release large spectrogram arrays before next variant
    del train_mcs_folds, test_mcs_folds, fold_outputs, completed_folds
    del all_pred, all_true, all_conf
    gc.collect()

    return (
        {
            "variant_key": variant_key,
            "label": spec["label"],
            "hamming": use_hamming,
            "reproduced_dat_path": str(spec["reproduced_dat"]),
            "normalization_mins": [round(float(x), 6) for x in mins],
            "normalization_maxs": [round(float(x), 6) for x in maxs],
            "official_dat_raw": official_dat,
            "official": official_metrics,
            "reproduced": reproduced_metrics,
            "per_fold": fold_summaries,
            "fold_acc_mean_pct": round(float(np.mean(fold_accs)), 4),
            "fold_acc_std_pct": round(float(np.std(fold_accs)), 4),
            "timing": {
                "spectrogram_all_5_folds_wall_s": spec_meta[
                    "spectrogram_all_5_folds_wall_s"
                ],
                "spectrogram_total_windows": spec_meta["spectrogram_total_windows"],
                "ftime_bulk_ms_per_window": spec_meta["ftime_bulk_ms_per_window"],
                "ftime_single_window": spec_meta["ftime_single_window"],
                "ptime_cpu": ptime_info,
                "total_5_fold_train_wall_s": round(
                    sum(f["wall_time_s"] for f in fold_summaries), 2
                ),
            },
        },
        folds_trained,
    )


# ---------------------------------------------------------------------------
# 5. CSV Table & Multi-Panel Visualization Export
# ---------------------------------------------------------------------------
def write_comparison_csv(
    out_csv: Path, variant_results: dict[str, dict[str, Any]]
) -> None:
    """Write clean side-by-side Official vs Reproduced comparison CSV."""
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []

    for vkey, res in variant_results.items():
        vlabel = res["label"]
        off = res["official"]
        rep = res["reproduced"]

        summary_pairs = [
            ("acc", off["acc_pct"], rep["acc_pct"]),
            ("macro_f1", off["macro_f1_pct"], rep["macro_f1_pct"]),
            ("macro_precision", off["macro_precision_pct"], rep["macro_precision_pct"]),
            ("macro_recall", off["macro_recall_pct"], rep["macro_recall_pct"]),
            (
                "macro_ap_softmax",
                off["macro_ap_softmax_pct"],
                rep["macro_ap_softmax_pct"],
            ),
            ("ap_legacy_dat", off["ap_legacy_pct"], rep["ap_legacy_pct"]),
        ]
        for metric_name, off_val, rep_val in summary_pairs:
            rows.append(
                {
                    "Variant": vlabel,
                    "Metric": metric_name,
                    "Official_Published": f"{off_val:.2f}",
                    "Reproduced": f"{rep_val:.2f}",
                    "Diff_pp": f"{rep_val - off_val:+.2f}",
                }
            )

        for terr in EXPECTED_TERRAINS:
            short = TERRAIN_SHORT[terr]
            o_t = off["per_terrain"][terr]
            r_t = rep["per_terrain"][terr]
            for prefix, field in [
                ("p", "precision_pct"),
                ("r", "recall_pct"),
                ("f", "f1_pct"),
            ]:
                rows.append(
                    {
                        "Variant": vlabel,
                        "Metric": f"{prefix}-{short}",
                        "Official_Published": f"{o_t[field]:.2f}",
                        "Reproduced": f"{r_t[field]:.2f}",
                        "Diff_pp": f"{r_t[field] - o_t[field]:+.2f}",
                    }
                )

    with out_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=[
                "Variant",
                "Metric",
                "Official_Published",
                "Reproduced",
                "Diff_pp",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)


def _plot_cm_panel(
    ax: plt.Axes,
    cm_pct: np.ndarray,
    title: str,
    cmap: str = "Blues",
) -> None:
    """Render a clean, legible row-normalized confusion matrix heatmap."""
    im = ax.imshow(cm_pct, interpolation="nearest", cmap=cmap, vmin=0.0, vmax=100.0)
    ax.set_title(title, fontsize=11, fontweight="bold", pad=10)
    tick_marks = np.arange(len(TERRAIN_DISPLAY))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(TERRAIN_DISPLAY, rotation=30, ha="right", fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(TERRAIN_DISPLAY, fontsize=9)
    ax.set_ylabel("True Terrain", fontsize=9.5)
    ax.set_xlabel("Predicted Terrain", fontsize=9.5)

    for i in range(cm_pct.shape[0]):
        for j in range(cm_pct.shape[1]):
            val = cm_pct[i, j]
            color = "white" if val >= 55.0 else "#1f2937"
            weight = "bold" if i == j else "normal"
            ax.text(
                j,
                i,
                f"{val:.1f}%",
                ha="center",
                va="center",
                color=color,
                fontsize=8.5,
                fontweight=weight,
            )
    ax.set_xticks(np.arange(-0.5, len(TERRAIN_DISPLAY), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(TERRAIN_DISPLAY), 1), minor=True)
    ax.grid(which="minor", color="#e5e7eb", linestyle="-", linewidth=0.6)
    ax.tick_params(which="minor", bottom=False, left=False)
    return im


def generate_validation_plot(
    out_png: Path, variant_results: dict[str, dict[str, Any]]
) -> None:
    """Generate high-DPI multi-panel confusion matrix & per-terrain P/R/F1 figure."""
    out_png.parent.mkdir(parents=True, exist_ok=True)
    variants = [k for k in ["hamming", "nohamming"] if k in variant_results]

    n_rows = len(variants) + 1
    fig = plt.figure(figsize=(14.5, 4.7 * n_rows), dpi=220)
    gs = fig.add_gridspec(
        n_rows,
        2,
        height_ratios=[1.15] * len(variants) + [1.05],
        hspace=0.45,
        wspace=0.28,
    )

    for row_idx, vkey in enumerate(variants):
        res = variant_results[vkey]
        off_cm = np.asarray(res["official"]["confusion_matrix_row_norm_pct"])
        rep_cm = np.asarray(res["reproduced"]["confusion_matrix_row_norm_pct"])
        vlabel = res["label"]

        ax_off = fig.add_subplot(gs[row_idx, 0])
        _plot_cm_panel(
            ax_off,
            off_cm,
            f"Official BorealTC ({vlabel}) — Acc: {res['official']['acc_pct']:.2f}%",
            cmap="Blues",
        )

        ax_rep = fig.add_subplot(gs[row_idx, 1])
        diff = res["reproduced"]["acc_pct"] - res["official"]["acc_pct"]
        _plot_cm_panel(
            ax_rep,
            rep_cm,
            f"Our Reproduction ({vlabel}) — Acc: {res['reproduced']['acc_pct']:.2f}% ({diff:+.2f} pp)",
            cmap="Greens",
        )

    # Bottom row: Per-terrain Precision, Recall, F1 comparison per variant
    x = np.arange(len(TERRAIN_DISPLAY))
    bar_w = 0.13

    for col_idx, vkey in enumerate(variants[:2]):
        ax_bar = fig.add_subplot(gs[len(variants), col_idx])
        res = variant_results[vkey]
        off_t = res["official"]["per_terrain"]
        rep_t = res["reproduced"]["per_terrain"]

        off_p = [off_t[t]["precision_pct"] for t in EXPECTED_TERRAINS]
        rep_p = [rep_t[t]["precision_pct"] for t in EXPECTED_TERRAINS]
        off_r = [off_t[t]["recall_pct"] for t in EXPECTED_TERRAINS]
        rep_r = [rep_t[t]["recall_pct"] for t in EXPECTED_TERRAINS]
        off_f = [off_t[t]["f1_pct"] for t in EXPECTED_TERRAINS]
        rep_f = [rep_t[t]["f1_pct"] for t in EXPECTED_TERRAINS]

        ax_bar.bar(x - 2.5 * bar_w, off_p, bar_w, label="Official P", color="#93c5fd")
        ax_bar.bar(x - 1.5 * bar_w, rep_p, bar_w, label="Repro P", color="#1d4ed8")
        ax_bar.bar(x - 0.5 * bar_w, off_r, bar_w, label="Official R", color="#fcd34d")
        ax_bar.bar(x + 0.5 * bar_w, rep_r, bar_w, label="Repro R", color="#d97706")
        ax_bar.bar(x + 1.5 * bar_w, off_f, bar_w, label="Official F1", color="#86efac")
        ax_bar.bar(x + 2.5 * bar_w, rep_f, bar_w, label="Repro F1", color="#15803d")

        ax_bar.set_title(
            f"Per-Terrain Precision / Recall / F1 — {res['label']}",
            fontsize=11,
            fontweight="bold",
            pad=8,
        )
        ax_bar.set_xticks(x)
        ax_bar.set_xticklabels(TERRAIN_DISPLAY, fontsize=9)
        ax_bar.set_ylabel("Score (%)", fontsize=9.5)
        ax_bar.set_ylim(75, 102)
        ax_bar.grid(axis="y", linestyle="--", alpha=0.45)
        ax_bar.legend(ncol=3, fontsize=7.8, loc="lower right", frameon=True)

    fig.suptitle(
        "BorealTC-Only 2D-CNN Validation (5-Fold CV, N = 17,954 Windows, 26,631 Params)",
        fontsize=13.5,
        fontweight="bold",
        y=0.985,
    )
    fig.subplots_adjust(top=0.93, bottom=0.06, left=0.07, right=0.97)
    fig.savefig(out_png, dpi=220)
    plt.close(fig)


# ---------------------------------------------------------------------------
# 6. Main Entrypoint
# ---------------------------------------------------------------------------
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Reproduce original BorealTC 2D-CNN (1.7 s Hamming & Non-Hamming) strictly on data/borealtc/."
    )
    parser.add_argument(
        "--variants",
        nargs="+",
        choices=["hamming", "nohamming"],
        default=["hamming", "nohamming"],
        help="Variants to run (default: hamming nohamming).",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=2,
        help="PyTorch CPU thread count (default: 2).",
    )
    parser.add_argument(
        "--max-epochs",
        type=int,
        default=MAX_EPOCHS,
        help=f"Maximum training epochs per fold (default: {MAX_EPOCHS}).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        default=None,
        help="Optional directory for per-fold resumable checkpoints (not needed for single-shot runs).",
    )
    parser.add_argument(
        "--max-folds-per-run",
        type=int,
        default=None,
        help="Optional max number of new folds to train in this invocation before pausing cleanly.",
    )
    return parser.parse_args()


def _needs_raw_preprocessing(
    variants: list[str], checkpoint_dir: Path | None
) -> bool:
    """Return True if raw preprocessing must be executed in this invocation."""
    if checkpoint_dir is None:
        return True
    if not (checkpoint_dir / "prep_meta.json").is_file():
        return True
    for vkey in variants:
        all_folds_done = all(
            (checkpoint_dir / f"{vkey}_fold_{k + 1}.json").is_file()
            and (checkpoint_dir / f"{vkey}_fold_{k + 1}.npz").is_file()
            for k in range(N_FOLDS)
        )
        spec_cached = (
            (checkpoint_dir / f"{vkey}_spec_meta.json").is_file()
            and (checkpoint_dir / f"{vkey}_spec_data.npz").is_file()
        )
        if not all_folds_done and not spec_cached:
            return True
    return False


def main() -> None:
    args = parse_args()
    run_start_utc = datetime.now(timezone.utc).isoformat()
    t_all0 = time.perf_counter()

    torch.set_num_threads(args.threads)
    print(f"[START] BorealTC-Only 2D-CNN Validation @ {run_start_utc}", flush=True)
    print(
        f"[ENV] Python {platform.python_version()} | PyTorch {torch.__version__} "
        f"(threads={torch.get_num_threads()}, cuda={torch.cuda.is_available()}) | "
        f"NumPy {np.__version__} | SciPy {scipy.__version__} | "
        f"scikit-learn {sklearn.__version__}",
        flush=True,
    )

    # 1. Strict BorealTC-only startup guard & NumPy 2.x float64 shim
    borealtc_dir = enforce_borealtc_only_guard(REPO_ROOT)
    install_numpy2_dft_shim()

    checkpoint_dir: Path | None = args.checkpoint_dir
    if checkpoint_dir is not None:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
        print(f"[CHECKPOINT] Using checkpoint directory: {checkpoint_dir}", flush=True)

    # 2. Shared upstream BorealTC preprocessing (executed once or reloaded from prep_meta)
    summary: pd.DataFrame | None = None
    aug_train: list[dict[str, np.ndarray]] | None = None
    aug_test: list[dict[str, np.ndarray]] | None = None

    if _needs_raw_preprocessing(args.variants, checkpoint_dir):
        summary = pd.DataFrame({"columns": pd.Series(SENSOR_COLUMNS)})

        t_prep0 = time.perf_counter()
        terr_dfs = preprocessing.get_recordings(borealtc_dir, summary)
        t_getrec = time.perf_counter() - t_prep0

        loaded_imu_terrains = sorted(terr_dfs["imu"]["terrain"].unique().tolist())
        loaded_pro_terrains = sorted(terr_dfs["pro"]["terrain"].unique().tolist())
        assert "MIXED" not in loaded_imu_terrains and "MIXED" not in loaded_pro_terrains, (
            "MIXED terrain must be excluded from 5-class validation."
        )
        assert loaded_imu_terrains == EXPECTED_TERRAINS, (
            f"Unexpected IMU terrains: {loaded_imu_terrains}"
        )
        assert loaded_pro_terrains == EXPECTED_TERRAINS, (
            f"Unexpected PRO terrains: {loaded_pro_terrains}"
        )
        print(
            f"[DATA OK] Loaded 5 pure terrains ({loaded_imu_terrains}; MIXED excluded) "
            f"in {t_getrec:.2f}s | IMU rows={len(terr_dfs['imu']):,} "
            f"({summary.loc['imu', 'sampling_freq']} Hz) | "
            f"PRO rows={len(terr_dfs['pro']):,} ({summary.loc['pro', 'sampling_freq']} Hz)",
            flush=True,
        )

        t_part0 = time.perf_counter()
        train_parts, test_parts = preprocessing.partition_data(
            terr_dfs,
            summary,
            PART_WINDOW,
            N_FOLDS,
            random_state=RANDOM_STATE,
        )
        t_part = time.perf_counter() - t_part0

        n_partitions_fold0_train = len(train_parts[0]["imu"])
        n_partitions_fold0_test = len(test_parts[0]["imu"])
        n_partitions_total = n_partitions_fold0_train + n_partitions_fold0_test
        print(
            f"[PARTITION OK] 5 s non-overlapping partitions={n_partitions_total} "
            f"(Fold 1: {n_partitions_fold0_train} train / {n_partitions_fold0_test} test) "
            f"in {t_part:.2f}s",
            flush=True,
        )

        t_aug0 = time.perf_counter()
        aug_train, aug_test = preprocessing.augment_data(
            train_parts,
            test_parts,
            summary,
            moving_window=MOVING_WINDOW,
            stride=STRIDE,
            homogeneous=HOMOGENEOUS_AUGMENTATION,
        )
        t_aug = time.perf_counter() - t_aug0

        # Assert exact 5-fold window counts and per-class distribution
        fold_train_counts = [int(f["imu"].shape[0]) for f in aug_train]
        fold_test_counts = [int(f["imu"].shape[0]) for f in aug_test]
        total_test_windows = sum(fold_test_counts)
        all_test_labels = np.concatenate(
            [f["imu"][:, 0, ch_cols["terr_idx"]].astype(np.int64) for f in aug_test]
        )
        class_counts = [
            int((all_test_labels == c).sum()) for c in range(len(EXPECTED_TERRAINS))
        ]

        assert total_test_windows == EXPECTED_TOTAL_TEST_WINDOWS, (
            f"Total 5-fold test count mismatch: {total_test_windows} != {EXPECTED_TOTAL_TEST_WINDOWS}"
        )
        assert class_counts == EXPECTED_CLASS_COUNTS, (
            f"Per-class test counts mismatch: {class_counts} != {EXPECTED_CLASS_COUNTS}"
        )
        print(
            f"[AUGMENT OK] Homogeneous 1.7 s windows (stride={STRIDE}s) generated in {t_aug:.2f}s | "
            f"Total 5-fold test windows={total_test_windows:,} | "
            f"Class counts={class_counts} (EXACT match with official .npy)",
            flush=True,
        )

        data_verification = {
            "total_5s_partitions": n_partitions_total,
            "fold_train_window_counts": fold_train_counts,
            "fold_test_window_counts": fold_test_counts,
            "total_5fold_test_windows": total_test_windows,
            "per_class_test_counts": dict(zip(EXPECTED_TERRAINS, class_counts)),
            "shared_preprocessing_wall_s": {
                "get_recordings_s": round(t_getrec, 2),
                "partition_data_s": round(t_part, 2),
                "augment_data_s": round(t_aug, 2),
            },
        }
        if checkpoint_dir is not None:
            prep_meta_path = checkpoint_dir / "prep_meta.json"
            if not prep_meta_path.is_file():
                prep_meta_path.write_text(
                    json.dumps(
                        {
                            "first_run_start_utc": run_start_utc,
                            "data_verification": data_verification,
                        },
                        indent=2,
                    )
                    + "\n",
                    encoding="utf-8",
                )
            else:
                saved_prep = json.loads(prep_meta_path.read_text(encoding="utf-8"))
                run_start_utc = saved_prep["first_run_start_utc"]
                data_verification = saved_prep["data_verification"]

        # Free raw DataFrames and 5 s partitions before training
        del terr_dfs, train_parts, test_parts
        gc.collect()
    else:
        assert checkpoint_dir is not None
        saved_prep = json.loads(
            (checkpoint_dir / "prep_meta.json").read_text(encoding="utf-8")
        )
        run_start_utc = saved_prep["first_run_start_utc"]
        data_verification = saved_prep["data_verification"]
        print(
            "[CHECKPOINT] Reloaded verified preprocessing metadata (all required spectrograms cached).",
            flush=True,
        )

    # 3. Run full 5-fold CV for each requested variant
    variant_results: dict[str, dict[str, Any]] = {}
    folds_trained_total = 0
    paused = False

    for variant_key in args.variants:
        budget_rem = (
            None
            if args.max_folds_per_run is None
            else max(0, args.max_folds_per_run - folds_trained_total)
        )
        res, trained_here = run_variant(
            variant_key=variant_key,
            aug_train=aug_train,
            aug_test=aug_test,
            summary=summary,
            repo_root=REPO_ROOT,
            max_epochs=args.max_epochs,
            checkpoint_dir=checkpoint_dir,
            fold_budget_remaining=budget_rem,
        )
        folds_trained_total += trained_here
        if res is None:
            paused = True
            break
        variant_results[variant_key] = res

    if paused:
        print(
            f"\n[PAUSED] Trained {folds_trained_total} fold(s) this invocation "
            f"in {(time.perf_counter() - t_all0) / 60.0:.2f} min. "
            "Re-run with the same --checkpoint-dir to resume.",
            flush=True,
        )
        return

    # 4. Save structured JSON summary, CSV comparison table, and multi-panel plot
    run_end_utc = datetime.now(timezone.utc).isoformat()
    prep_s = sum(data_verification["shared_preprocessing_wall_s"].values())
    compute_wall_s = prep_s + sum(
        v["timing"]["spectrogram_all_5_folds_wall_s"]
        + v["timing"]["total_5_fold_train_wall_s"]
        for v in variant_results.values()
    )
    total_wall_s = (
        round(compute_wall_s, 2)
        if checkpoint_dir is not None
        else round(time.perf_counter() - t_all0, 2)
    )

    summary_payload = {
        "metadata": {
            "run_start_utc": run_start_utc,
            "run_end_utc": run_end_utc,
            "total_wall_time_s": total_wall_s,
            "dataset_scope": "data/borealtc ONLY (data/vulpi absent, MIXED excluded)",
            "terrains": EXPECTED_TERRAINS,
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "cpu_count": os.cpu_count(),
            "torch_version": torch.__version__,
            "torch_num_threads": torch.get_num_threads(),
            "cuda_available": torch.cuda.is_available(),
            "numpy_version": np.__version__,
            "scipy_version": scipy.__version__,
            "sklearn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
        },
        "pipeline_config": {
            "random_state": RANDOM_STATE,
            "n_folds": N_FOLDS,
            "part_window_s": PART_WINDOW,
            "moving_window_s": MOVING_WINDOW,
            "stride_s": STRIDE,
            "homogeneous_augmentation": HOMOGENEOUS_AUGMENTATION,
            "time_window_s": TIME_WINDOW,
            "time_overlap_s": TIME_OVERLAP,
            "filter_size": list(FILTER_SIZE),
            "num_filters": NUM_FILTERS,
            "trainable_parameters": EXPECTED_MODEL_PARAMS,
            "valid_perc": VALID_PERC,
            "optimizer": "AdamW",
            "init_learn_rate": INIT_LEARN_RATE,
            "scheduler": "ReduceLROnPlateau",
            "learn_drop_factor": LEARN_DROP_FACTOR,
            "reduce_lr_patience": REDUCE_LR_PATIENCE,
            "max_epochs": args.max_epochs,
            "minibatch_size": MINIBATCH_SIZE,
            "early_stopping_patience": VALID_PATIENCE,
            "gradient_clip_max_norm": GRADIENT_THRESHOLD,
            "dropout": DROPOUT,
            "loss": "CrossEntropyLoss",
            "checkpoint_selection": "best_val_loss",
        },
        "data_verification": data_verification,
        "variants": variant_results,
    }

    summary_json_path = REPO_ROOT / "validation/metrics/cnn_validation_summary.json"
    summary_json_path.parent.mkdir(parents=True, exist_ok=True)
    summary_json_path.write_text(
        json.dumps(summary_payload, indent=2) + "\n", encoding="utf-8"
    )
    print(f"\n[SAVED] {summary_json_path}", flush=True)

    comparison_csv_path = REPO_ROOT / "validation/metrics/cnn_validation_comparison.csv"
    write_comparison_csv(comparison_csv_path, variant_results)
    print(f"[SAVED] {comparison_csv_path}", flush=True)

    plot_path = (
        REPO_ROOT / "validation/plots/borealtc_cnn_validation_confusion_matrix.png"
    )
    generate_validation_plot(plot_path, variant_results)
    print(f"[SAVED] {plot_path}", flush=True)

    print(
        f"\n[COMPLETE] All validation runs & artifacts finished (total compute: {total_wall_s / 60.0:.2f} min).",
        flush=True,
    )


if __name__ == "__main__":
    main()
