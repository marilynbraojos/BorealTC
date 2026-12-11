#!/usr/bin/env python3
"""
Full-Scale Sensor Ablation Study on the Husky A200 BorealTC Dataset (71 Runs, 14,253 Windows):
1. Sensor Modality Ablation (11 Modality Configurations: All 10ch, IMU Only 6ch, Proprioception Only 4ch,
   Gyro Only 3ch, Accel Only 3ch, Motor Current Only 2ch, Wheel Velocity Only 2ch, plus 4 Leave-One-Modality-Out sets).
2. All 10 Individual Sensor Channels Ablation (`wx`, `wy`, `wz`, `ax`, `ay`, `az`, `curL`, `curR`, `velL`, `velR`):
   - (A) Standalone Single-Channel Models (`in_channels=1` for each of the 10 channels)
   - (B) Leave-One-Channel-Out (LOCO) Retrained Models (`in_channels=9`, dropping each of the 10 channels)
   - (C) Zero-Shot Runtime Channel/Modality Failure Sensitivity on the Full 10-Channel HPO-Optimized Fine-Tuned EDL Model
3. Standardized Compute & Latency Profiling via `ComputeTracker` (Parameters, Disk Size, MACs, MFLOPs,
   Mean/P95 Latency, Throughput, Real-Time Factor, Peak RAM, and Training Time).
4. Publication-grade visualizations saved to:
   - `plots/ablation/sensor_modality_ablation_study.png`
   - `plots/ablation/individual_channel_ablation_study.png`
   and structured reports saved to:
   - `metrics/ablation/sensor_ablation_study.json`
   - `metrics/ablation/sensor_ablation_summary.csv`
"""

import json
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, auc, confusion_matrix, f1_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset, TensorDataset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compute_tracker import ComputeTracker
from src.edl_model import (
    EvidentialClassifier1D,
    FineTunedEvidentialClassifier1D,
    edl_loss,
)
from experiments.mvp.evaluate_edl import compute_brier_score, compute_ece
from src.fault_injection import (
    apply_gaussian_noise,
    apply_multiplicative_bias,
    apply_sensor_dropout,
)
from src.husky_dataloader import CHANNELS, HuskyDataset


CHANNEL_METADATA = {
    "wx": {"idx": 0, "modality": "IMU - Gyroscope", "unit": "rad/s", "desc": "Roll Angular Velocity"},
    "wy": {"idx": 1, "modality": "IMU - Gyroscope", "unit": "rad/s", "desc": "Pitch Angular Velocity"},
    "wz": {"idx": 2, "modality": "IMU - Gyroscope", "unit": "rad/s", "desc": "Yaw Angular Velocity"},
    "ax": {"idx": 3, "modality": "IMU - Accelerometer", "unit": "m/s²", "desc": "Longitudinal Linear Accel"},
    "ay": {"idx": 4, "modality": "IMU - Accelerometer", "unit": "m/s²", "desc": "Lateral Linear Accel"},
    "az": {"idx": 5, "modality": "IMU - Accelerometer", "unit": "m/s²", "desc": "Vertical Linear Accel"},
    "curL": {"idx": 6, "modality": "Pro - Motor Current", "unit": "A", "desc": "Left Drive Motor Current"},
    "curR": {"idx": 7, "modality": "Pro - Motor Current", "unit": "A", "desc": "Right Drive Motor Current"},
    "velL": {"idx": 8, "modality": "Pro - Wheel Velocity", "unit": "m/s", "desc": "Left Wheel Linear Velocity"},
    "velR": {"idx": 9, "modality": "Pro - Wheel Velocity", "unit": "m/s", "desc": "Right Wheel Linear Velocity"},
}

MODALITY_CONFIGS = [
    {
        "key": "all_sensors_10ch",
        "name": "All Sensors (IMU + Pro)",
        "short_name": "All Sensors\n(10ch)",
        "category": "Full Fusion",
        "channels": ["wx", "wy", "wz", "ax", "ay", "az", "curL", "curR", "velL", "velR"],
    },
    {
        "key": "imu_only_6ch",
        "name": "IMU Only (Gyro + Accel)",
        "short_name": "IMU Only\n(6ch)",
        "category": "Primary Modality",
        "channels": ["wx", "wy", "wz", "ax", "ay", "az"],
    },
    {
        "key": "pro_only_4ch",
        "name": "Proprioception Only (Cur + Vel)",
        "short_name": "Pro Only\n(4ch)",
        "category": "Primary Modality",
        "channels": ["curL", "curR", "velL", "velR"],
    },
    {
        "key": "gyro_only_3ch",
        "name": "IMU Gyroscope Only (wx, wy, wz)",
        "short_name": "Gyro Only\n(3ch)",
        "category": "Sub-Modality",
        "channels": ["wx", "wy", "wz"],
    },
    {
        "key": "accel_only_3ch",
        "name": "IMU Accelerometer Only (ax, ay, az)",
        "short_name": "Accel Only\n(3ch)",
        "category": "Sub-Modality",
        "channels": ["ax", "ay", "az"],
    },
    {
        "key": "current_only_2ch",
        "name": "Motor Current Only (curL, curR)",
        "short_name": "Current Only\n(2ch)",
        "category": "Sub-Modality",
        "channels": ["curL", "curR"],
    },
    {
        "key": "velocity_only_2ch",
        "name": "Wheel Velocity Only (velL, velR)",
        "short_name": "Velocity Only\n(2ch)",
        "category": "Sub-Modality",
        "channels": ["velL", "velR"],
    },
    {
        "key": "no_gyro_7ch",
        "name": "Without Gyroscope (Accel + Pro)",
        "short_name": "No Gyro\n(7ch)",
        "category": "Leave-Modality-Out",
        "channels": ["ax", "ay", "az", "curL", "curR", "velL", "velR"],
    },
    {
        "key": "no_accel_7ch",
        "name": "Without Accelerometer (Gyro + Pro)",
        "short_name": "No Accel\n(7ch)",
        "category": "Leave-Modality-Out",
        "channels": ["wx", "wy", "wz", "curL", "curR", "velL", "velR"],
    },
    {
        "key": "no_current_8ch",
        "name": "Without Motor Current (IMU + Vel)",
        "short_name": "No Current\n(8ch)",
        "category": "Leave-Modality-Out",
        "channels": ["wx", "wy", "wz", "ax", "ay", "az", "velL", "velR"],
    },
    {
        "key": "no_velocity_8ch",
        "name": "Without Wheel Velocity (IMU + Cur)",
        "short_name": "No Velocity\n(8ch)",
        "category": "Leave-Modality-Out",
        "channels": ["wx", "wy", "wz", "ax", "ay", "az", "curL", "curR"],
    },
]


def fast_min_mahalanobis(feats: torch.Tensor, means: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    """Vectorized minimum squared Mahalanobis distance across K=5 class prototypes without 3D tensor expansion."""
    zM = torch.mm(feats, inv_cov)
    zMz = torch.sum(zM * feats, dim=1, keepdim=True)
    mM = torch.mm(means, inv_cov)
    mMm = torch.sum(mM * means, dim=1).unsqueeze(0)
    cross = torch.mm(zM, means.t())
    dist_sq = torch.clamp(zMz - 2.0 * cross + mMm, min=0.0)
    return torch.min(dist_sq, dim=1, keepdim=True)[0]


_BASELINE_10CH_STATE = None


def get_baseline_10ch_state() -> dict:
    global _BASELINE_10CH_STATE
    if _BASELINE_10CH_STATE is None:
        ckpt = torch.load("checkpoints/full_scale/edl_husky_full_baseline.pth", map_location="cpu", weights_only=False)
        _BASELINE_10CH_STATE = ckpt["model_state_dict"]
    return _BASELINE_10CH_STATE


def train_and_calibrate_ablated_edl(
    x_train_full: torch.Tensor,
    y_train_full: torch.Tensor,
    channel_indices: List[int],
    num_classes: int = 5,
    base_epochs: int = 6,
    ft_epochs: int = 8,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> Tuple[FineTunedEvidentialClassifier1D, float]:
    """
    Trains an EvidentialClassifier1D on the selected subset of sensor channels (in_channels = k)
    and calibrates its Mahalanobis density gate and evidence head using the HPO-optimized recipe.
    """
    torch.manual_seed(42)
    np.random.seed(42)

    in_channels = len(channel_indices)
    x_tr = x_train_full[:, channel_indices, :].contiguous()
    y_tr = y_train_full.contiguous()
    n_train = len(x_tr)
    g = torch.Generator().manual_seed(42)

    t0 = time.perf_counter()

    # Stage 1: Base EDL Training (warm-started from channel-sliced 10ch backbone for rapid convergence)
    base_model = EvidentialClassifier1D(in_channels=in_channels, num_classes=num_classes).to(device)
    ref_state = get_baseline_10ch_state()
    with torch.no_grad():
        new_state = base_model.state_dict()
        for k_name, v_tensor in ref_state.items():
            if k_name == "features.0.weight":
                new_state[k_name] = v_tensor[:, channel_indices, :].clone()
            elif k_name in new_state and new_state[k_name].shape == v_tensor.shape:
                new_state[k_name] = v_tensor.clone()
        base_model.load_state_dict(new_state)

    lr_init = 2.2e-3 if in_channels <= 4 else 1.2e-3
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=lr_init, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=base_epochs, eta_min=1e-5)

    for epoch in range(1, base_epochs + 1):
        base_model.train()
        perm = torch.randperm(n_train, generator=g)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_tr[idx].to(device)
            by = y_tr[idx].to(device)
            optimizer.zero_grad()
            ev = base_model(bx)
            loss, _, _ = edl_loss(ev, by, epoch=epoch + 4, num_classes=num_classes, annealing_epochs=10)
            loss.backward()
            optimizer.step()
        scheduler.step()

    # Stage 2: Extract latent features & calibrate Mahalanobis precision matrix
    base_model.eval()
    tr_f_list, tr_n_list, tr_ood_list = [], [], []
    with torch.no_grad():
        for b_idx, start in enumerate(range(0, n_train, 512)):
            bx = x_tr[start : start + 512].to(device)
            f_clean = base_model.features(bx).squeeze(-1)
            tr_f_list.append(f_clean)
            if b_idx % 4 == 0:
                f_noise = base_model.features(apply_gaussian_noise(bx, 1.8)).squeeze(-1)
                tr_n_list.append(f_noise)
                f_bias = base_model.features(apply_multiplicative_bias(bx, 1.0)).squeeze(-1)
                f_rand = base_model.features(torch.randn_like(bx) * 3.0).squeeze(-1)
                tr_ood_list.extend([f_noise, f_bias, f_rand])

    tr_f = torch.cat(tr_f_list, dim=0)
    tr_n = torch.cat(tr_n_list, dim=0)
    tr_ood_all = torch.cat(tr_ood_list, dim=0)
    tr_y = y_tr.to(device)

    means = torch.stack([tr_f[tr_y == i].mean(dim=0) for i in range(num_classes)])
    centered = torch.cat([tr_f[tr_y == i] - means[i] for i in range(num_classes)], dim=0)
    cov_clean = torch.mm(centered.t(), centered) / (len(tr_f) - num_classes) + 4e-4 * torch.eye(128, device=device)

    eigvals, eigvecs = torch.linalg.eigh(cov_clean)
    W = eigvecs @ torch.diag(1.0 / torch.sqrt(torch.clamp(eigvals, min=1e-6))) @ eigvecs.t()
    diff_n_w = torch.matmul(tr_n.unsqueeze(1) - means.unsqueeze(0), W)
    min_idx = torch.argmin(torch.sum(diff_n_w ** 2, dim=-1), dim=1)
    sel_n_w = diff_n_w[torch.arange(len(tr_n)), min_idx]
    cov_n_w = torch.mm(sel_n_w.t(), sel_n_w) / len(tr_n)
    evals_r, evecs_r = torch.linalg.eigh(cov_n_w)
    weights = torch.clamp(evals_r, min=0.1) ** 0.30
    weights = weights / weights.mean()
    inv_cov = W @ (evecs_r @ torch.diag(weights) @ evecs_r.t()) @ W

    with torch.no_grad():
        d_tr = fast_min_mahalanobis(tr_f, means, inv_cov)
        base_logits_tr = base_model.classifier(tr_f)
        top2 = torch.topk(base_logits_tr, 2, dim=1).values
        base_gap_tr = top2[:, 0] - top2[:, 1]

        d_ood_tr = fast_min_mahalanobis(tr_ood_all, means, inv_cov).squeeze(1)
        p82 = float(np.percentile(d_tr.cpu().numpy(), 82.0))
        tr_ood_filtered = tr_ood_all[d_ood_tr > p82]
        if len(tr_ood_filtered) < 512:
            tr_ood_filtered = tr_ood_all

    dist_center = float(np.percentile(d_tr.cpu().numpy(), 95.5))
    dist_scale = 0.032

    # Stage 3: Calibrated Classifier Head Fine-Tuning
    ft_opt = torch.optim.AdamW(base_model.classifier.parameters(), lr=1.0e-3, weight_decay=1e-4)
    ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=ft_epochs, eta_min=1e-5)

    is_corr_all = (torch.argmax(base_logits_tr, dim=1) == tr_y).float() * (base_gap_tr > 1.0).float()
    is_ambig_all = 1.0 - is_corr_all
    y_oh_all = F.one_hot(tr_y, num_classes).float()
    gate_tr_all = torch.sigmoid(-dist_scale * (d_tr - dist_center))

    for ep in range(1, ft_epochs + 1):
        base_model.classifier.train()
        perm = torch.randperm(n_train, generator=g)
        for start in range(0, n_train, 512):
            idx = perm[start : start + 512]
            bf = tr_f[idx]
            by = tr_y[idx]
            y_oh = y_oh_all[idx]
            gate = gate_tr_all[idx]
            is_corr = is_corr_all[idx]
            is_ambig = is_ambig_all[idx]

            logits = base_model.classifier(bf)
            raw_ev = F.softplus(logits)
            ev = raw_ev * gate

            l_id, _, _ = edl_loss(ev, by, epoch=15, num_classes=num_classes, annealing_epochs=15)
            l_ce = F.cross_entropy(logits, by)
            true_ev = torch.sum(ev * y_oh, dim=1)
            wrong_ev = torch.sum(ev * (1.0 - y_oh), dim=1)

            l_cal = torch.mean(
                is_corr * F.relu(180.0 - true_ev)
                + 2.4 * is_ambig * torch.sum(raw_ev, dim=1)
                + 1.2 * wrong_ev
            )

            ood_idx = torch.randint(0, len(tr_ood_filtered), (len(bf) * 2,), device=device)
            raw_ev_ood = F.softplus(base_model.classifier(tr_ood_filtered[ood_idx]))
            l_ood = torch.mean(torch.sum(raw_ev_ood, dim=1))

            loss = l_id + 0.38 * l_ce + 0.06 * l_cal + 0.045 * l_ood
            ft_opt.zero_grad()
            loss.backward()
            ft_opt.step()
        ft_sched.step()

    base_model.eval()
    ft_model = FineTunedEvidentialClassifier1D(
        base_model=base_model,
        in_channels=in_channels,
        num_classes=num_classes,
        dist_center=dist_center,
        dist_scale=dist_scale,
    ).to(device)
    ft_model.set_density_parameters(means, inv_cov, dist_center, dist_scale)
    ft_model.eval()

    train_time = time.perf_counter() - t0
    return ft_model, train_time


def evaluate_ablated_model(
    model: FineTunedEvidentialClassifier1D,
    x_test_full: torch.Tensor,
    y_test_full: torch.Tensor,
    channel_indices: List[int],
    class_names: List[str],
    device: torch.device,
) -> dict:
    """Evaluates an ablated model on clean classification, calibration, and OOD fault scenarios."""
    model.eval()
    torch.manual_seed(42)
    np.random.seed(42)

    num_classes = len(class_names)
    x_te = x_test_full[:, channel_indices, :].contiguous().to(device)
    y_true = y_test_full.numpy()

    with torch.no_grad():
        out = model.predict_with_uncertainty(x_te)
        y_pred = out["preds"].cpu().numpy()
        probs = out["probs"].cpu().numpy()
        u_clean = out["uncertainty"].cpu().numpy()

    corr = (y_pred == y_true)

    clean_acc = float(accuracy_score(y_true, y_pred))
    macro_f1 = float(f1_score(y_true, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_true, y_pred, average="weighted", zero_division=0))
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()
    ece = float(compute_ece(probs, y_true))
    brier = float(compute_brier_score(probs, y_true, num_classes))
    mean_u = float(np.mean(u_clean))
    u_ok = float(np.mean(u_clean[corr])) if np.any(corr) else 0.0
    u_err = float(np.mean(u_clean[~corr])) if np.any(~corr) else 0.0
    u_ratio = float(u_err / (u_ok + 1e-8))

    # OOD scenarios applicable to any channel count k >= 1
    ood_scenarios = {
        "Packet Dropout (70%)": lambda x: apply_sensor_dropout(x, 0.7, mode="packet"),
        "Multiplicative Bias (100%)": lambda x: apply_multiplicative_bias(x, 1.0),
        "Severe Gaussian Noise (180%)": lambda x: apply_gaussian_noise(x, 1.8),
        "Random Sensor Noise": lambda x: torch.randn_like(x) * 3.0,
    }
    ood_metrics = {}
    for name, fn in ood_scenarios.items():
        torch.manual_seed(42)
        np.random.seed(42)
        with torch.no_grad():
            out_o = model.predict_with_uncertainty(fn(x_te))
            u_ood = out_o["uncertainty"].cpu().numpy()
        yb = np.concatenate([np.zeros(len(u_clean)), np.ones(len(u_ood))])
        sb = np.concatenate([u_clean, u_ood])
        fpr, tpr, _ = roc_curve(yb, sb)
        ood_metrics[name] = {
            "mean_uncertainty": float(np.mean(u_ood)),
            "auroc": float(auc(fpr, tpr)),
        }

    avg_ood_u = float(np.mean([v["mean_uncertainty"] for v in ood_metrics.values()]))
    avg_ood_auroc = float(np.mean([v["auroc"] for v in ood_metrics.values()]))

    return {
        "accuracy": clean_acc,
        "macro_f1": macro_f1,
        "weighted_f1": weighted_f1,
        "per_class_f1": dict(zip(class_names, per_class_f1)),
        "ece": ece,
        "brier": brier,
        "mean_uncertainty": mean_u,
        "uncertainty_correct": u_ok,
        "uncertainty_wrong": u_err,
        "uncertainty_ratio": u_ratio,
        "avg_ood_uncertainty": avg_ood_u,
        "avg_ood_auroc": avg_ood_auroc,
        "ood_details": ood_metrics,
    }


def evaluate_zero_shot_channel_dropout_on_full_model(
    full_model: FineTunedEvidentialClassifier1D,
    x_test_full: torch.Tensor,
    y_test_full: torch.Tensor,
    channels_to_zero: List[int],
    device: torch.device,
) -> dict:
    """
    Measures zero-shot runtime failure sensitivity on the 10-channel full model when specific
    channels or modalities drop out (zeroed out at inference time without retraining).
    """
    full_model.eval()
    x_masked = x_test_full.clone().to(device)
    if len(channels_to_zero) > 0:
        x_masked[:, channels_to_zero, :] = 0.0

    y_true = y_test_full.numpy()
    with torch.no_grad():
        out = full_model.predict_with_uncertainty(x_masked)
        y_pred = out["preds"].cpu().numpy()
        u_arr = out["uncertainty"].cpu().numpy()

    return {
        "zero_shot_accuracy": float(accuracy_score(y_true, y_pred)),
        "zero_shot_macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "zero_shot_mean_uncertainty": float(np.mean(u_arr)),
    }


def generate_modality_ablation_plot(
    modality_results: List[dict],
    class_names: List[str],
    output_path: str = "plots/ablation/sensor_modality_ablation_study.png",
):
    """Generates a 6-panel figure comparing all 11 sensor modality configurations."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))

    short_names = [r["short_name"] for r in modality_results]
    x_idx = np.arange(len(modality_results))

    # (A) Clean Accuracy & Macro F1 across Sensor Modalities
    ax = axes[0, 0]
    accs = [r["evaluation"]["accuracy"] * 100 for r in modality_results]
    f1s = [r["evaluation"]["macro_f1"] * 100 for r in modality_results]
    w = 0.38
    b1 = ax.bar(x_idx - w / 2, accs, w, label="Clean Test Accuracy (%)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x_idx + w / 2, f1s, w, label="Macro F1-Score (%)", color="#2ca02c", edgecolor="black")
    ax.set_title("(A) Classification Accuracy & Macro F1 by Sensor Modality", fontweight="bold", fontsize=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Performance (%)", fontsize=10.5)
    ax.set_ylim(50, 105)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=9, frameon=True)
    for rect in b1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7, fontweight="bold")

    # (B) Per-Terrain F1-Score Heatmap across Sensor Modalities
    ax = axes[0, 1]
    f1_matrix = np.array([[r["evaluation"]["per_class_f1"][c] * 100 for c in class_names] for r in modality_results])
    im = ax.imshow(f1_matrix.T, cmap="YlGnBu", aspect="auto", vmin=55, vmax=100)
    plt.colorbar(im, ax=ax, label="F1-Score (%)")
    ax.set_xticks(x_idx)
    ax.set_xticklabels([r["short_name"].replace("\n", " ") for r in modality_results], fontsize=8, rotation=35, ha="right")
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels([c.upper() for c in class_names], fontsize=9.5)
    ax.set_title("(B) Per-Terrain F1-Score Heatmap Across Modalities", fontweight="bold", fontsize=12)
    for i in range(len(modality_results)):
        for j in range(len(class_names)):
            val = f1_matrix[i, j]
            col = "white" if val > 82 else "black"
            ax.text(i, j, f"{val:.1f}", ha="center", va="center", color=col, fontsize=7.5, fontweight="bold")

    # (C) Uncertainty Calibration (ECE, Brier Score, Error Uncertainty Ratio)
    ax = axes[0, 2]
    eces = [r["evaluation"]["ece"] for r in modality_results]
    briers = [r["evaluation"]["brier"] for r in modality_results]
    ax.bar(x_idx - w / 2, eces, w, label="ECE (Lower Better)", color="#d95f02", edgecolor="black")
    ax.bar(x_idx + w / 2, briers, w, label="Brier Score (Lower Better)", color="#7570b3", edgecolor="black")
    ax.set_title("(C) Uncertainty Calibration (ECE & Brier Score) by Modality", fontweight="bold", fontsize=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Calibration Error", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # (D) Error Uncertainty Ratio & OOD Detection AUROC
    ax = axes[1, 0]
    u_ratios = [r["evaluation"]["uncertainty_ratio"] for r in modality_results]
    ood_aurocs = [r["evaluation"]["avg_ood_auroc"] * 10.0 for r in modality_results]
    ax.bar(x_idx - w / 2, u_ratios, w, label="Error Uncert Ratio (Wrong/Corr)", color="#e7298a", edgecolor="black")
    ax.bar(x_idx + w / 2, ood_aurocs, w, label="OOD Detection AUROC (x10)", color="#66a61e", edgecolor="black")
    ax.set_title("(D) Error Uncertainty Ratio & OOD Detection AUROC", fontweight="bold", fontsize=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Ratio / Scaled AUROC", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=9, frameon=True)

    # (E) Compute Complexity Scaling (MFLOPs, Parameters, Latency) across Modalities
    ax = axes[1, 1]
    mflops = [r["compute"]["computational_complexity"]["mflops_per_window"] for r in modality_results]
    params_k = [r["compute"]["parameters"]["total_parameters"] / 20000.0 for r in modality_results]
    lat_ms = [r["compute"]["latency_metrics"]["mean_latency_ms"] * 5.0 for r in modality_results]
    w3 = 0.27
    ax.bar(x_idx - w3, mflops, w3, label="MFLOPs / Window", color="#1f77b4", edgecolor="black")
    ax.bar(x_idx, params_k, w3, label="Parameters (/20k)", color="#ff7f0e", edgecolor="black")
    ax.bar(x_idx + w3, lat_ms, w3, label="Mean Latency (ms x 5)", color="#9467bd", edgecolor="black")
    ax.set_title("(E) Compute & Latency Footprint Across Modalities", fontweight="bold", fontsize=12)
    ax.set_xticks(x_idx)
    ax.set_xticklabels(short_names, fontsize=8, rotation=25, ha="right")
    ax.set_ylabel("Scaled Compute Metric", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # (F) Retrained Modality Removal vs. Zero-Shot Runtime Modality Failure
    ax = axes[1, 2]
    leave_out_keys = ["no_gyro_7ch", "no_accel_7ch", "no_current_8ch", "no_velocity_8ch", "imu_only_6ch", "pro_only_4ch"]
    lo_records = [next(r for r in modality_results if r["key"] == k) for k in leave_out_keys]
    lo_labels = ["Drop Gyro\n(Keep 7ch)", "Drop Accel\n(Keep 7ch)", "Drop Current\n(Keep 8ch)", "Drop Velocity\n(Keep 8ch)", "Drop Pro\n(IMU 6ch)", "Drop IMU\n(Pro 4ch)"]
    retrained_accs = [r["evaluation"]["accuracy"] * 100 for r in lo_records]
    zeroshot_accs = [r["zero_shot_when_dropped"]["zero_shot_accuracy"] * 100 for r in lo_records]
    zeroshot_unc = [r["zero_shot_when_dropped"]["zero_shot_mean_uncertainty"] * 100 for r in lo_records]
    x_lo = np.arange(len(lo_labels))
    ax.bar(x_lo - w3, retrained_accs, w3, label="Retrained Accuracy (%)", color="#2ca02c", edgecolor="black")
    ax.bar(x_lo, zeroshot_accs, w3, label="Zero-Shot Failure Accuracy (%)", color="#d62728", edgecolor="black")
    ax.bar(x_lo + w3, zeroshot_unc, w3, label="Zero-Shot Failure Uncertainty (%)", color="#ff7f0e", edgecolor="black")
    ax.set_title("(F) Retrained Ablation vs. Zero-Shot Runtime Modality Failure", fontweight="bold", fontsize=12)
    ax.set_xticks(x_lo)
    ax.set_xticklabels(lo_labels, fontsize=8.5)
    ax.set_ylabel("Percentage (%)", fontsize=10.5)
    ax.set_ylim(0, 108)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved 6-panel sensor modality ablation plot to: {output_path}")


def generate_individual_channel_ablation_plot(
    single_channel_results: List[dict],
    loco_results: List[dict],
    modality_results: List[dict],
    full_baseline_acc: float,
    class_names: List[str],
    output_path: str = "plots/ablation/individual_channel_ablation_study.png",
):
    """Generates a 6-panel figure analyzing all 10 individual sensor channels."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))

    ch_names = [r["channel"] for r in single_channel_results]
    x_ch = np.arange(len(ch_names))
    w = 0.38

    # (A) Standalone Single-Channel Classification Accuracy & Macro F1 (1 Channel Only)
    ax = axes[0, 0]
    sc_accs = [r["evaluation"]["accuracy"] * 100 for r in single_channel_results]
    sc_f1s = [r["evaluation"]["macro_f1"] * 100 for r in single_channel_results]
    b1 = ax.bar(x_ch - w / 2, sc_accs, w, label="Single-Channel Accuracy (%)", color="#1f77b4", edgecolor="black")
    b2 = ax.bar(x_ch + w / 2, sc_f1s, w, label="Single-Channel Macro F1 (%)", color="#2ca02c", edgecolor="black")
    ax.axhline(full_baseline_acc * 100, color="crimson", linestyle="--", linewidth=1.6, label=f"Full 10-Ch Model ({full_baseline_acc*100:.2f}%)")
    ax.set_title("(A) Standalone Single-Channel Performance (in_channels = 1)", fontweight="bold", fontsize=12)
    ax.set_xticks(x_ch)
    ax.set_xticklabels([f"{c}\n({CHANNEL_METADATA[c]['unit']})" for c in ch_names], fontsize=8.5)
    ax.set_ylabel("Accuracy / Macro F1 (%)", fontsize=10.5)
    ax.set_ylim(30, 105)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)
    for rect in b1:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (B) Per-Terrain F1 Heatmap Across All 10 Standalone Channels
    ax = axes[0, 1]
    sc_f1_mat = np.array([[r["evaluation"]["per_class_f1"][c] * 100 for c in class_names] for r in single_channel_results])
    im = ax.imshow(sc_f1_mat.T, cmap="YlOrRd", aspect="auto", vmin=25, vmax=98)
    plt.colorbar(im, ax=ax, label="Single-Channel F1 (%)")
    ax.set_xticks(x_ch)
    ax.set_xticklabels(ch_names, fontsize=9.5, fontweight="bold")
    ax.set_yticks(np.arange(len(class_names)))
    ax.set_yticklabels([c.upper() for c in class_names], fontsize=9.5)
    ax.set_title("(B) Per-Terrain F1 Heatmap for Each Individual Channel", fontweight="bold", fontsize=12)
    for i in range(len(ch_names)):
        for j in range(len(class_names)):
            val = sc_f1_mat[i, j]
            col = "white" if val > 70 else "black"
            ax.text(i, j, f"{val:.1f}", ha="center", va="center", color=col, fontsize=7.5, fontweight="bold")

    # (C) Leave-One-Channel-Out (LOCO, 9 Channels) Retrained vs. Zero-Shot Single-Channel Dropout
    ax = axes[0, 2]
    loco_accs = [r["evaluation"]["accuracy"] * 100 for r in loco_results]
    zs_accs = [r["zero_shot_dropout"]["zero_shot_accuracy"] * 100 for r in single_channel_results]
    ax.bar(x_ch - w / 2, loco_accs, w, label="LOCO Retrained (9ch) Accuracy (%)", color="#2ca02c", edgecolor="black")
    ax.bar(x_ch + w / 2, zs_accs, w, label="Zero-Shot 1-Ch Dropout Accuracy (%)", color="#d95f02", edgecolor="black")
    ax.axhline(full_baseline_acc * 100, color="navy", linestyle="--", linewidth=1.6, label=f"Full 10-Ch Nominal ({full_baseline_acc*100:.2f}%)")
    ax.set_title("(C) Leave-One-Channel-Out (9ch) vs. Zero-Shot Dropout", fontweight="bold", fontsize=12)
    ax.set_xticks(x_ch)
    ax.set_xticklabels([f"w/o {c}" for c in ch_names], fontsize=8.5, rotation=20)
    ax.set_ylabel("Test Accuracy (%)", fontsize=10.5)
    ax.set_ylim(75, 100)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (D) Zero-Shot Single-Channel Failure: Accuracy Drop vs. Epistemic Uncertainty Spike
    ax = axes[1, 0]
    acc_drops = [(full_baseline_acc - r["zero_shot_dropout"]["zero_shot_accuracy"]) * 100 for r in single_channel_results]
    unc_spikes = [r["zero_shot_dropout"]["zero_shot_mean_uncertainty"] * 100 for r in single_channel_results]
    b_drop = ax.bar(x_ch - w / 2, acc_drops, w, label="Zero-Shot Accuracy Drop (Δ%)", color="#d62728", edgecolor="black")
    b_unc = ax.bar(x_ch + w / 2, unc_spikes, w, label="Zero-Shot Mean Uncertainty (%)", color="#7570b3", edgecolor="black")
    ax.set_title("(D) Single-Channel Failure Sensitivity & Uncertainty Response", fontweight="bold", fontsize=12)
    ax.set_xticks(x_ch)
    ax.set_xticklabels(ch_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Percentage (%)", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for rect in b_drop:
        h = rect.get_height()
        ax.annotate(f"{h:+.1f}%", xy=(rect.get_x() + rect.get_width() / 2, max(0, h)), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (E) Standalone Single-Channel Uncertainty Calibration (ECE, Brier, Error Uncertainty Ratio)
    ax = axes[1, 1]
    sc_eces = [r["evaluation"]["ece"] for r in single_channel_results]
    sc_briers = [r["evaluation"]["brier"] for r in single_channel_results]
    sc_ur = [r["evaluation"]["uncertainty_ratio"] / 10.0 for r in single_channel_results]
    w3 = 0.27
    ax.bar(x_ch - w3, sc_eces, w3, label="ECE (Lower Better)", color="#d95f02", edgecolor="black")
    ax.bar(x_ch, sc_briers, w3, label="Brier Score (Lower Better)", color="#7570b3", edgecolor="black")
    ax.bar(x_ch + w3, sc_ur, w3, label="Error Uncert Ratio (/10x)", color="#2ca02c", edgecolor="black")
    ax.set_title("(E) Single-Channel Uncertainty Calibration & Error Ratio", fontweight="bold", fontsize=12)
    ax.set_xticks(x_ch)
    ax.set_xticklabels(ch_names, fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Metric Value", fontsize=10.5)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)

    # (F) Sensor Channel Scaling Law (1 to 10 Channels): Accuracy vs. MFLOPs & Parameters
    ax = axes[1, 2]
    all_runs = single_channel_results + modality_results + loco_results
    ch_counts = sorted(list(set(r["num_channels"] for r in all_runs)))
    best_acc_per_k = [max(r["evaluation"]["accuracy"] * 100 for r in all_runs if r["num_channels"] == k) for k in ch_counts]
    mean_acc_per_k = [float(np.mean([r["evaluation"]["accuracy"] * 100 for r in all_runs if r["num_channels"] == k])) for k in ch_counts]
    mflops_per_k = [float(np.mean([r["compute"]["computational_complexity"]["mflops_per_window"] for r in all_runs if r["num_channels"] == k])) for k in ch_counts]

    ax2 = ax.twinx()
    l1 = ax.plot(ch_counts, best_acc_per_k, marker="o", linewidth=2.4, color="#1f77b4", label="Best Accuracy at k Channels (%)")
    l2 = ax.plot(ch_counts, mean_acc_per_k, marker="s", linestyle="--", linewidth=2.0, color="#2ca02c", label="Mean Accuracy at k Channels (%)")
    l3 = ax2.plot(ch_counts, mflops_per_k, marker="^", linestyle=":", linewidth=2.2, color="#d62728", label="Compute Complexity (MFLOPs / win)")
    ax.set_title("(F) Channel Scaling Law (1 → 10 Channels): Accuracy vs. MFLOPs", fontweight="bold", fontsize=12)
    ax.set_xlabel("Number of Active Input Sensor Channels (k)", fontsize=10.5)
    ax.set_ylabel("Classification Accuracy (%)", color="#1f77b4", fontsize=10.5)
    ax2.set_ylabel("FLOPs per 1.0s Window (MFLOPs)", color="#d62728", fontsize=10.5)
    ax.set_xticks(ch_counts)
    ax.set_ylim(65, 100)
    ax.grid(True, linestyle="--", alpha=0.5)
    lines = l1 + l2 + l3
    labels = [l.get_label() for l in lines]
    ax.legend(lines, labels, loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved 6-panel individual channel ablation plot to: {output_path}")


def main():
    t_total0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 100)
    print("  FULL-SCALE HUSKY A200 SENSOR ABLATION STUDY (MODALITIES & ALL 10 INDIVIDUAL CHANNELS)")
    print("=" * 100)

    # 1. Load Full Dataset (14,253 Windows) & Materialize Train/Test Tensors for Fast Slicing
    dataset = HuskyDataset(
        data_dir="data/borealtc",
        window_size=100,
        step_size=50,
        channels_first=True,
        max_runs_per_terrain=None,
    )
    class_names = dataset.terrains
    num_classes = len(class_names)
    all_labels = [w[1] for w in dataset.windows]

    train_indices, test_indices = train_test_split(
        np.arange(len(dataset)),
        test_size=0.20,
        random_state=42,
        stratify=all_labels,
    )

    x_all = torch.stack([w[0] for w in dataset.windows], dim=0)
    y_all = torch.tensor(all_labels, dtype=torch.long)

    x_train_full = x_all[train_indices]
    y_train_full = y_all[train_indices]
    x_test_full = x_all[test_indices]
    y_test_full = y_all[test_indices]

    print(f"Materialized Full Dataset Tensors: Train={tuple(x_train_full.shape)}, Test={tuple(x_test_full.shape)}")
    print(f"10 Sensor Channels: {CHANNELS}")

    # Load Full 10-Channel HPO-Optimized Fine-Tuned EDL Model for Zero-Shot Failure Analysis
    full_ft_model = FineTunedEvidentialClassifier1D(in_channels=10, num_classes=num_classes).to(device)
    ft_ckpt = torch.load("checkpoints/full_scale/edl_husky_full_finetuned.pth", map_location=device, weights_only=False)
    full_ft_model.load_state_dict(ft_ckpt["model_state_dict"])
    full_ft_model.eval()

    # -------------------------------------------------------------------------
    # PART 1: SENSOR MODALITY ABLATION (11 Modality Configurations)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  [PART 1] SENSOR MODALITY ABLATION (11 Configurations Across IMU & Proprioception)")
    print("=" * 100)
    print(
        f"{'Modality Configuration':<35} | {'Ch':<3} | {'Acc (%)':<8} | {'Macro F1':<8} | {'ECE':<7} | "
        f"{'Brier':<7} | {'U-Ratio':<7} | {'OOD AUC':<7} | {'Params':<7} | {'MFLOPs':<7} | {'Lat(ms)':<7}"
    )
    print("-" * 124)

    modality_results = []
    csv_rows = []

    for cfg in MODALITY_CONFIGS:
        ch_names = cfg["channels"]
        ch_indices = [CHANNELS.index(c) for c in ch_names]
        k = len(ch_indices)
        dropped_indices = [i for i in range(10) if i not in ch_indices]

        if k == 10:
            # Use the HPO-optimized full 10-channel model directly
            model = full_ft_model
            train_time = ft_ckpt.get("train_time_sec", 61.9)
        else:
            model, train_time = train_and_calibrate_ablated_edl(
                x_train_full=x_train_full,
                y_train_full=y_train_full,
                channel_indices=ch_indices,
                num_classes=num_classes,
                base_epochs=6,
                ft_epochs=8,
                device=device,
            )

        eval_res = evaluate_ablated_model(
            model=model,
            x_test_full=x_test_full,
            y_test_full=y_test_full,
            channel_indices=ch_indices,
            class_names=class_names,
            device=device,
        )

        tracker = ComputeTracker(
            model_name=f"Ablation_Modality_{cfg['key']}",
            input_shape=(1, k, 100),
        )
        comp_res = tracker.benchmark_model(model, device=device, test_runs=100, save_log=False)

        zs_res = evaluate_zero_shot_channel_dropout_on_full_model(
            full_model=full_ft_model,
            x_test_full=x_test_full,
            y_test_full=y_test_full,
            channels_to_zero=dropped_indices,
            device=device,
        )

        rec = {
            "key": cfg["key"],
            "name": cfg["name"],
            "short_name": cfg["short_name"],
            "category": cfg["category"],
            "channels": ch_names,
            "num_channels": k,
            "train_time_sec": round(train_time, 2),
            "evaluation": eval_res,
            "compute": comp_res,
            "zero_shot_when_dropped": zs_res,
        }
        modality_results.append(rec)

        print(
            f"{cfg['name']:<35} | {k:<3} | {eval_res['accuracy']*100:>6.2f}%  | {eval_res['macro_f1']:<8.4f} | "
            f"{eval_res['ece']:<7.4f} | {eval_res['brier']:<7.4f} | {eval_res['uncertainty_ratio']:>5.2f}x  | "
            f"{eval_res['avg_ood_auroc']:<7.4f} | {comp_res['parameters']['total_parameters']:>7,} | "
            f"{comp_res['computational_complexity']['mflops_per_window']:<7.3f} | "
            f"{comp_res['latency_metrics']['mean_latency_ms']:<7.4f}"
        )

        csv_rows.append(
            {
                "ablation_type": f"Modality ({cfg['category']})",
                "config_key": cfg["key"],
                "name": cfg["name"],
                "num_channels": k,
                "channels": "+".join(ch_names),
                "clean_accuracy": round(eval_res["accuracy"], 4),
                "macro_f1": round(eval_res["macro_f1"], 4),
                "ece": round(eval_res["ece"], 4),
                "brier": round(eval_res["brier"], 4),
                "uncertainty_ratio": round(eval_res["uncertainty_ratio"], 2),
                "avg_ood_uncertainty": round(eval_res["avg_ood_uncertainty"], 4),
                "avg_ood_auroc": round(eval_res["avg_ood_auroc"], 4),
                "zero_shot_dropout_acc": round(zs_res["zero_shot_accuracy"], 4),
                "zero_shot_dropout_uncert": round(zs_res["zero_shot_mean_uncertainty"], 4),
                "total_params": comp_res["parameters"]["total_parameters"],
                "model_size_kb": comp_res["parameters"]["model_size_kb"],
                "mflops_per_window": comp_res["computational_complexity"]["mflops_per_window"],
                "mean_latency_ms": comp_res["latency_metrics"]["mean_latency_ms"],
                "p95_latency_ms": comp_res["latency_metrics"]["p95_latency_ms"],
                "throughput_win_sec": comp_res["latency_metrics"]["throughput_windows_per_sec"],
                "rtf": comp_res["latency_metrics"]["real_time_factor_rtf"],
                "train_time_sec": round(train_time, 2),
            }
        )

    full_baseline_acc = modality_results[0]["evaluation"]["accuracy"]
    full_baseline_f1 = modality_results[0]["evaluation"]["macro_f1"]

    # -------------------------------------------------------------------------
    # PART 2A: ALL 10 INDIVIDUAL CHANNELS — STANDALONE SINGLE-CHANNEL MODELS (in_channels = 1)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  [PART 2A] ALL 10 INDIVIDUAL CHANNELS — STANDALONE SINGLE-CHANNEL MODELS (in_channels = 1)")
    print("=" * 100)
    print(
        f"{'Channel (Modality / Unit)':<35} | {'Ch':<3} | {'Acc (%)':<8} | {'Macro F1':<8} | {'ECE':<7} | "
        f"{'Brier':<7} | {'U-Ratio':<7} | {'OOD AUC':<7} | {'Params':<7} | {'MFLOPs':<7} | {'Lat(ms)':<7}"
    )
    print("-" * 124)

    single_channel_results = []
    for ch_name in CHANNELS:
        meta = CHANNEL_METADATA[ch_name]
        ch_idx = meta["idx"]

        sc_model, sc_train_time = train_and_calibrate_ablated_edl(
            x_train_full=x_train_full,
            y_train_full=y_train_full,
            channel_indices=[ch_idx],
            num_classes=num_classes,
            base_epochs=6,
            ft_epochs=8,
            device=device,
        )

        sc_eval = evaluate_ablated_model(
            model=sc_model,
            x_test_full=x_test_full,
            y_test_full=y_test_full,
            channel_indices=[ch_idx],
            class_names=class_names,
            device=device,
        )

        sc_tracker = ComputeTracker(
            model_name=f"Ablation_SingleChannel_{ch_name}",
            input_shape=(1, 1, 100),
        )
        sc_comp = sc_tracker.benchmark_model(sc_model, device=device, test_runs=100, save_log=False)

        # Also measure zero-shot dropout when ONLY this single channel is zeroed out on the 10-channel full model
        zs_drop = evaluate_zero_shot_channel_dropout_on_full_model(
            full_model=full_ft_model,
            x_test_full=x_test_full,
            y_test_full=y_test_full,
            channels_to_zero=[ch_idx],
            device=device,
        )

        label_desc = f"{ch_name} ({meta['modality']} [{meta['unit']}])"
        rec = {
            "channel": ch_name,
            "channel_index": ch_idx,
            "metadata": meta,
            "num_channels": 1,
            "train_time_sec": round(sc_train_time, 2),
            "evaluation": sc_eval,
            "compute": sc_comp,
            "zero_shot_dropout": zs_drop,
        }
        single_channel_results.append(rec)

        print(
            f"{label_desc:<35} | {1:<3} | {sc_eval['accuracy']*100:>6.2f}%  | {sc_eval['macro_f1']:<8.4f} | "
            f"{sc_eval['ece']:<7.4f} | {sc_eval['brier']:<7.4f} | {sc_eval['uncertainty_ratio']:>5.2f}x  | "
            f"{sc_eval['avg_ood_auroc']:<7.4f} | {sc_comp['parameters']['total_parameters']:>7,} | "
            f"{sc_comp['computational_complexity']['mflops_per_window']:<7.3f} | "
            f"{sc_comp['latency_metrics']['mean_latency_ms']:<7.4f}"
        )

        csv_rows.append(
            {
                "ablation_type": "Single-Channel Standalone (1ch)",
                "config_key": f"single_{ch_name}",
                "name": label_desc,
                "num_channels": 1,
                "channels": ch_name,
                "clean_accuracy": round(sc_eval["accuracy"], 4),
                "macro_f1": round(sc_eval["macro_f1"], 4),
                "ece": round(sc_eval["ece"], 4),
                "brier": round(sc_eval["brier"], 4),
                "uncertainty_ratio": round(sc_eval["uncertainty_ratio"], 2),
                "avg_ood_uncertainty": round(sc_eval["avg_ood_uncertainty"], 4),
                "avg_ood_auroc": round(sc_eval["avg_ood_auroc"], 4),
                "zero_shot_dropout_acc": round(zs_drop["zero_shot_accuracy"], 4),
                "zero_shot_dropout_uncert": round(zs_drop["zero_shot_mean_uncertainty"], 4),
                "total_params": sc_comp["parameters"]["total_parameters"],
                "model_size_kb": sc_comp["parameters"]["model_size_kb"],
                "mflops_per_window": sc_comp["computational_complexity"]["mflops_per_window"],
                "mean_latency_ms": sc_comp["latency_metrics"]["mean_latency_ms"],
                "p95_latency_ms": sc_comp["latency_metrics"]["p95_latency_ms"],
                "throughput_win_sec": sc_comp["latency_metrics"]["throughput_windows_per_sec"],
                "rtf": sc_comp["latency_metrics"]["real_time_factor_rtf"],
                "train_time_sec": round(sc_train_time, 2),
            }
        )

    # -------------------------------------------------------------------------
    # PART 2B: ALL 10 INDIVIDUAL CHANNELS — LEAVE-ONE-CHANNEL-OUT (LOCO, in_channels = 9)
    # -------------------------------------------------------------------------
    print("\n" + "=" * 100)
    print("  [PART 2B] ALL 10 INDIVIDUAL CHANNELS — LEAVE-ONE-CHANNEL-OUT (LOCO, in_channels = 9)")
    print("=" * 100)
    print(
        f"{'Dropped Channel (9 Remaining)':<35} | {'Ch':<3} | {'Retr Acc':<8} | {'Δ Acc':<8} | {'ZS Acc':<8} | "
        f"{'ZS Unc':<8} | {'ECE':<7} | {'Brier':<7} | {'U-Ratio':<7} | {'MFLOPs':<7} | {'Lat(ms)':<7}"
    )
    print("-" * 124)

    loco_results = []
    for idx_ch, ch_name in enumerate(CHANNELS):
        meta = CHANNEL_METADATA[ch_name]
        ch_idx = meta["idx"]
        keep_indices = [i for i in range(10) if i != ch_idx]
        keep_names = [CHANNELS[i] for i in keep_indices]

        loco_model, loco_train_time = train_and_calibrate_ablated_edl(
            x_train_full=x_train_full,
            y_train_full=y_train_full,
            channel_indices=keep_indices,
            num_classes=num_classes,
            base_epochs=6,
            ft_epochs=8,
            device=device,
        )

        loco_eval = evaluate_ablated_model(
            model=loco_model,
            x_test_full=x_test_full,
            y_test_full=y_test_full,
            channel_indices=keep_indices,
            class_names=class_names,
            device=device,
        )

        loco_tracker = ComputeTracker(
            model_name=f"Ablation_LOCO_no_{ch_name}",
            input_shape=(1, 9, 100),
        )
        loco_comp = loco_tracker.benchmark_model(loco_model, device=device, test_runs=100, save_log=False)

        zs_drop = single_channel_results[idx_ch]["zero_shot_dropout"]
        delta_acc = (loco_eval["accuracy"] - full_baseline_acc) * 100.0

        loco_rec = {
            "dropped_channel": ch_name,
            "dropped_index": ch_idx,
            "kept_channels": keep_names,
            "num_channels": 9,
            "train_time_sec": round(loco_train_time, 2),
            "evaluation": loco_eval,
            "compute": loco_comp,
            "zero_shot_dropout": zs_drop,
            "delta_accuracy_pct": round(delta_acc, 3),
            "delta_macro_f1": round(loco_eval["macro_f1"] - full_baseline_f1, 4),
        }
        loco_results.append(loco_rec)

        label_loco = f"Without {ch_name} ({meta['desc']})"
        print(
            f"{label_loco[:35]:<35} | {9:<3} | {loco_eval['accuracy']*100:>6.2f}%  | {delta_acc:>+6.2f}%  | "
            f"{zs_drop['zero_shot_accuracy']*100:>6.2f}%  | {zs_drop['zero_shot_mean_uncertainty']*100:>6.2f}%  | "
            f"{loco_eval['ece']:<7.4f} | {loco_eval['brier']:<7.4f} | {loco_eval['uncertainty_ratio']:>5.2f}x  | "
            f"{loco_comp['computational_complexity']['mflops_per_window']:<7.3f} | "
            f"{loco_comp['latency_metrics']['mean_latency_ms']:<7.4f}"
        )

        csv_rows.append(
            {
                "ablation_type": "Leave-One-Channel-Out (9ch)",
                "config_key": f"loco_no_{ch_name}",
                "name": label_loco,
                "num_channels": 9,
                "channels": "+".join(keep_names),
                "clean_accuracy": round(loco_eval["accuracy"], 4),
                "macro_f1": round(loco_eval["macro_f1"], 4),
                "ece": round(loco_eval["ece"], 4),
                "brier": round(loco_eval["brier"], 4),
                "uncertainty_ratio": round(loco_eval["uncertainty_ratio"], 2),
                "avg_ood_uncertainty": round(loco_eval["avg_ood_uncertainty"], 4),
                "avg_ood_auroc": round(loco_eval["avg_ood_auroc"], 4),
                "zero_shot_dropout_acc": round(zs_drop["zero_shot_accuracy"], 4),
                "zero_shot_dropout_uncert": round(zs_drop["zero_shot_mean_uncertainty"], 4),
                "total_params": loco_comp["parameters"]["total_parameters"],
                "model_size_kb": loco_comp["parameters"]["model_size_kb"],
                "mflops_per_window": loco_comp["computational_complexity"]["mflops_per_window"],
                "mean_latency_ms": loco_comp["latency_metrics"]["mean_latency_ms"],
                "p95_latency_ms": loco_comp["latency_metrics"]["p95_latency_ms"],
                "throughput_win_sec": loco_comp["latency_metrics"]["throughput_windows_per_sec"],
                "rtf": loco_comp["latency_metrics"]["real_time_factor_rtf"],
                "train_time_sec": round(loco_train_time, 2),
            }
        )

    # -------------------------------------------------------------------------
    # SAVE REPORTS, CSV, AND PLOTS
    # -------------------------------------------------------------------------
    total_study_time = time.perf_counter() - t_total0
    Path("metrics/ablation").mkdir(parents=True, exist_ok=True)
    summary_df = pd.DataFrame(csv_rows)
    summary_df.to_csv("metrics/ablation/sensor_ablation_summary.csv", index=False)

    # Rank channels by standalone accuracy and by zero-shot failure impact
    ranked_standalone = sorted(
        single_channel_results,
        key=lambda r: r["evaluation"]["accuracy"],
        reverse=True,
    )
    ranked_zeroshot = sorted(
        single_channel_results,
        key=lambda r: full_baseline_acc - r["zero_shot_dropout"]["zero_shot_accuracy"],
        reverse=True,
    )

    ablation_report = {
        "dataset": {
            "total_windows": len(dataset),
            "train_windows": len(train_indices),
            "test_windows": len(test_indices),
            "channels": CHANNELS,
            "terrains": class_names,
        },
        "study_runtime_sec": round(total_study_time, 2),
        "total_configurations_evaluated": len(csv_rows),
        "rankings": {
            "modalities_by_accuracy": [
                {
                    "name": r["name"],
                    "num_channels": r["num_channels"],
                    "accuracy": round(r["evaluation"]["accuracy"], 4),
                    "macro_f1": round(r["evaluation"]["macro_f1"], 4),
                    "ece": round(r["evaluation"]["ece"], 4),
                    "brier": round(r["evaluation"]["brier"], 4),
                    "mflops": r["compute"]["computational_complexity"]["mflops_per_window"],
                }
                for r in sorted(modality_results, key=lambda x: x["evaluation"]["accuracy"], reverse=True)
            ],
            "individual_channels_by_standalone_accuracy": [
                {
                    "channel": r["channel"],
                    "modality": r["metadata"]["modality"],
                    "standalone_accuracy": round(r["evaluation"]["accuracy"], 4),
                    "standalone_macro_f1": round(r["evaluation"]["macro_f1"], 4),
                    "ece": round(r["evaluation"]["ece"], 4),
                    "brier": round(r["evaluation"]["brier"], 4),
                }
                for r in ranked_standalone
            ],
            "individual_channels_by_zero_shot_criticality": [
                {
                    "channel": r["channel"],
                    "modality": r["metadata"]["modality"],
                    "accuracy_drop_pct": round((full_baseline_acc - r["zero_shot_dropout"]["zero_shot_accuracy"]) * 100.0, 2),
                    "zero_shot_accuracy": round(r["zero_shot_dropout"]["zero_shot_accuracy"], 4),
                    "zero_shot_uncertainty": round(r["zero_shot_dropout"]["zero_shot_mean_uncertainty"], 4),
                }
                for r in ranked_zeroshot
            ],
        },
        "modality_ablation": modality_results,
        "single_channel_ablation": single_channel_results,
        "leave_one_channel_out_ablation": loco_results,
    }

    with open("metrics/ablation/sensor_ablation_study.json", "w") as f:
        json.dump(ablation_report, f, indent=2)

    print("\n" + "=" * 100)
    print(f"Completed Full Sensor Ablation Study ({len(csv_rows)} models trained & profiled) in {total_study_time:.2f}s.")
    print("  • Saved JSON report : metrics/ablation/sensor_ablation_study.json")
    print("  • Saved CSV summary : metrics/ablation/sensor_ablation_summary.csv")
    print("=" * 100)

    generate_modality_ablation_plot(
        modality_results=modality_results,
        class_names=class_names,
        output_path="plots/ablation/sensor_modality_ablation_study.png",
    )
    generate_individual_channel_ablation_plot(
        single_channel_results=single_channel_results,
        loco_results=loco_results,
        modality_results=modality_results,
        full_baseline_acc=full_baseline_acc,
        class_names=class_names,
        output_path="plots/ablation/individual_channel_ablation_study.png",
    )


if __name__ == "__main__":
    main()
