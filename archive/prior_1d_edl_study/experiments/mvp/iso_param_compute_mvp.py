#!/usr/bin/env python3
"""
Phase 1 (MVP): Iso-Parameter Computational Cost & Compute-Time Study — EDL vs. 3-CNN Deep Ensemble.

Evaluates the true compute-time and computational-cost differences between Evidential Deep Learning
(Baseline EDL & Fine-Tuned EDL with Mahalanobis Gate) and a 3-CNN Deep Ensemble when TOTAL PARAMETER
COUNT IS HELD STRICTLY CONSTANT (0-parameter difference, 0.000% mismatch):

  Regime A — Compact Budget (Exactly 45,669 Parameters):
    • Baseline EDL (45.7K)          : 1 × (32, 64, 128), h=64  -> 45,669 params
    • Fine-Tuned EDL (45.7K)        : 1 × (32, 64, 128), h=64  -> 45,669 params (+ Mahalanobis gate)
    • Iso-Param 3-CNN Ensemble      : 3 × (17, 37, 75),  h=31  -> 45,669 params (diff = 0)

  Regime B — High-Capacity Budget (Exactly 137,007 Parameters):
    • Wide Baseline EDL (137.0K)    : 1 × (60, 112, 218), h=116 -> 137,007 params (diff = 0)
    • Wide Fine-Tuned EDL (137.0K)  : 1 × (60, 112, 218), h=116 -> 137,007 params (+ Mahalanobis gate)
    • Standard 3-CNN Ensemble       : 3 × (32, 64, 128),  h=64  -> 137,007 params

Runs on the 10-run MVP Husky A200 dataset (427 sliding windows: 341 train / 86 test) to diagnose
training time, layer-wise FLOPs/MACs, batch-size latency scaling (B=1, 16, 64), UQ post-processing
overhead, and accuracy/calibration trade-offs — directly informing the Full-Scale implementation.
"""

import copy
import json
import sys
import time
import tracemalloc
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, auc, f1_score, roc_curve
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Subset

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compute_tracker import count_parameters, estimate_model_macs
from src.deep_ensemble_model import DeepEnsembleCNN
from src.edl_model import EvidentialClassifier1D, FineTunedEvidentialClassifier1D, edl_loss
from experiments.mvp.evaluate_edl import compute_brier_score, compute_ece
from src.fault_injection import (
    apply_gaussian_noise,
    apply_multiplicative_bias,
    apply_sensor_dropout,
)
from src.husky_dataloader import HuskyDataset, MVP_RUNS


REGIME_CONFIGS = {
    "45.7K": {
        "target_params": 45669,
        "edl_conv": (32, 64, 128),
        "edl_hidden": 64,
        "ens_conv": (17, 37, 75),
        "ens_hidden": 31,
    },
    "137.0K": {
        "target_params": 137007,
        "edl_conv": (60, 112, 218),
        "edl_hidden": 116,
        "ens_conv": (32, 64, 128),
        "ens_hidden": 64,
    },
}


def compute_layerwise_macs(model: nn.Module, input_shape: Tuple[int, int, int] = (1, 10, 100)) -> dict:
    """Computes exact per-layer MACs breakdown (Conv1, Conv2, Conv3, Linear, Mahalanobis Gate)."""
    device = next(model.parameters()).device
    conv_macs = []
    linear_macs = []

    def conv_hook(module, inp, out):
        b, out_c, out_l = out.shape
        conv_macs.append(int(b * out_c * out_l * module.in_channels * module.kernel_size[0] // module.groups))

    def lin_hook(module, inp, out):
        b = out.shape[0]
        linear_macs.append(int(b * module.in_features * module.out_features))

    hooks = []
    for m in model.modules():
        if isinstance(m, nn.Conv1d):
            hooks.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear):
            hooks.append(m.register_forward_hook(lin_hook))

    model.eval()
    with torch.no_grad():
        _ = model(torch.randn(input_shape, device=device))
    for h in hooks:
        h.remove()

    # Aggregate by layer position across members (for ensemble, every 3 convs = 1 member)
    num_members = getattr(model, "num_members", 1)
    conv1_macs = sum(conv_macs[i] for i in range(0, len(conv_macs), 3))
    conv2_macs = sum(conv_macs[i] for i in range(1, len(conv_macs), 3))
    conv3_macs = sum(conv_macs[i] for i in range(2, len(conv_macs), 3))
    fc_macs = sum(linear_macs)

    mahal_macs = 0
    if hasattr(model, "density_initialized") and bool(model.density_initialized.item()):
        b = input_shape[0]
        k_cls, feat_dim = model.means.shape
        mahal_macs = int(b * (k_cls * feat_dim * feat_dim + k_cls * feat_dim))

    total_macs = conv1_macs + conv2_macs + conv3_macs + fc_macs + mahal_macs
    return {
        "num_members": num_members,
        "conv1_macs": conv1_macs,
        "conv2_macs": conv2_macs,
        "conv3_macs": conv3_macs,
        "classifier_linear_macs": fc_macs,
        "mahalanobis_gate_macs": mahal_macs,
        "total_macs": total_macs,
        "total_flops": 2 * total_macs,
        "mflops": round(2 * total_macs / 1e6, 4),
    }


def benchmark_inference_detailed(
    model: nn.Module,
    device: torch.device,
    batch_sizes: Tuple[int, ...] = (1, 16, 64),
    window_duration_sec: float = 1.0,
) -> dict:
    """
    Benchmarks both `forward()` and `predict_with_uncertainty()` across multiple batch sizes
    (B=1 real-time streaming, B=16, B=64) plus peak RAM and micro-stage latency decomposition.
    """
    model.eval()
    results = {}

    for bs in batch_sizes:
        warmup = 80 if bs == 1 else 40
        runs = 400 if bs == 1 else (250 if bs == 16 else 150)
        x = torch.randn((bs, 10, 100), device=device)

        # 1. Raw forward()
        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            fwd_ms = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                fwd_ms.append((t1 - t0) * 1000.0)

        # 2. Full UQ inference: predict_with_uncertainty()
        with torch.no_grad():
            for _ in range(warmup):
                _ = model.predict_with_uncertainty(x)
            uq_ms = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model.predict_with_uncertainty(x)
                t1 = time.perf_counter()
                uq_ms.append((t1 - t0) * 1000.0)

        fwd_arr = np.array(fwd_ms)
        uq_arr = np.array(uq_ms)

        mean_fwd_batch = float(np.mean(fwd_arr))
        mean_uq_batch = float(np.mean(uq_arr))
        per_sample_uq_ms = mean_uq_batch / bs

        # Peak RAM during predict_with_uncertainty
        tracemalloc.start()
        with torch.no_grad():
            _ = model.predict_with_uncertainty(x)
        _, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results[f"B{bs}"] = {
            "batch_size": bs,
            "forward_mean_ms": round(mean_fwd_batch, 4),
            "forward_p50_ms": round(float(np.median(fwd_arr)), 4),
            "forward_p95_ms": round(float(np.percentile(fwd_arr, 95)), 4),
            "forward_per_sample_ms": round(mean_fwd_batch / bs, 4),
            "uq_mean_ms": round(mean_uq_batch, 4),
            "uq_p50_ms": round(float(np.median(uq_arr)), 4),
            "uq_std_ms": round(float(np.std(uq_arr)), 4),
            "uq_p95_ms": round(float(np.percentile(uq_arr, 95)), 4),
            "uq_p99_ms": round(float(np.percentile(uq_arr, 99)), 4),
            "uq_per_sample_ms": round(per_sample_uq_ms, 4),
            "uq_overhead_ms": round(mean_uq_batch - mean_fwd_batch, 4),
            "throughput_win_per_sec": round((1000.0 / mean_uq_batch) * bs, 2),
            "rtf_at_batch": round((per_sample_uq_ms / 1000.0) / window_duration_sec, 6),
            "peak_ram_mb": round(peak_ram / (1024.0 * 1024.0), 4),
        }

    # 3. Micro-stage latency decomposition at B=1 and B=64
    decomp = {}
    for bs in (1, 64):
        x = torch.randn((bs, 10, 100), device=device)
        runs = 300 if bs == 1 else 150
        with torch.no_grad():
            if isinstance(model, DeepEnsembleCNN):
                # Warmup
                for _ in range(40):
                    for m in model.members:
                        _ = m.features(x)
                # Backbone (all 3 members)
                t_bb = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    feats = [m.features(x).squeeze(-1) for m in model.members]
                    t1 = time.perf_counter()
                    t_bb.append((t1 - t0) * 1000.0)
                # Classifier heads (all 3 members)
                t_clf = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    logits = [m.classifier(f) / model.temperature for m, f in zip(model.members, feats)]
                    t1 = time.perf_counter()
                    t_clf.append((t1 - t0) * 1000.0)
                # UQ post-processing (softmax + stack + entropy + aleatoric + BALD MI + std)
                t_uq = []
                max_ent = np.log(model.num_classes)
                for _ in range(runs):
                    t0 = time.perf_counter()
                    m_probs = [F.softmax(lg, dim=-1) for lg in logits]
                    stacked = torch.stack(m_probs, dim=0)
                    mean_p = torch.mean(stacked, dim=0)
                    _ = torch.max(mean_p, dim=1)
                    tot_e = -torch.sum(mean_p * torch.log(mean_p + 1e-8), dim=1) / max_ent
                    mem_e = -torch.sum(stacked * torch.log(stacked + 1e-8), dim=2)
                    alea_e = torch.mean(mem_e, dim=0) / max_ent
                    _ = torch.clamp(tot_e - alea_e, min=0.0)
                    _ = torch.std(stacked, dim=0).mean(dim=1)
                    t1 = time.perf_counter()
                    t_uq.append((t1 - t0) * 1000.0)

                decomp[f"B{bs}"] = {
                    "backbone_ms": round(float(np.mean(t_bb)), 4),
                    "classifier_ms": round(float(np.mean(t_clf)), 4),
                    "uq_gate_or_entropy_ms": round(float(np.mean(t_uq)), 4),
                }
            else:
                # EDL (Baseline or Fine-Tuned)
                for _ in range(40):
                    _ = model.features(x)
                t_bb = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    feat = model.features(x).squeeze(-1)
                    t1 = time.perf_counter()
                    t_bb.append((t1 - t0) * 1000.0)
                t_clf = []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    raw_ev = F.softplus(model.classifier(feat))
                    t1 = time.perf_counter()
                    t_clf.append((t1 - t0) * 1000.0)
                t_uq = []
                is_ft = isinstance(model, FineTunedEvidentialClassifier1D) and bool(model.density_initialized.item())
                for _ in range(runs):
                    t0 = time.perf_counter()
                    if is_ft:
                        diff = feat.unsqueeze(1) - model.means.unsqueeze(0)
                        diff_inv = torch.matmul(diff, model.inv_cov)
                        dist_sq = torch.sum(diff_inv * diff, dim=-1)
                        min_d, _ = torch.min(dist_sq, dim=1, keepdim=True)
                        gate = torch.sigmoid(-model.dist_scale * (min_d - model.dist_center))
                        ev = raw_ev * gate
                    else:
                        ev = raw_ev
                    alpha = ev + 1.0
                    S = torch.sum(alpha, dim=1, keepdim=True)
                    probs = alpha / S
                    _ = model.num_classes / S.squeeze(1)
                    _ = torch.max(probs, dim=1)
                    t1 = time.perf_counter()
                    t_uq.append((t1 - t0) * 1000.0)

                # Also test vectorized Mahalanobis gate latency if Fine-Tuned (informs Full-Scale!)
                vec_mahal_ms = None
                if is_ft:
                    mM = torch.mm(model.means, model.inv_cov)
                    mMm = torch.sum(mM * model.means, dim=1).unsqueeze(0)
                    t_vec = []
                    for _ in range(runs):
                        t0 = time.perf_counter()
                        zM = torch.mm(feat, model.inv_cov)
                        zMz = torch.sum(zM * feat, dim=1, keepdim=True)
                        dist_sq = torch.clamp(zMz - 2.0 * torch.mm(zM, model.means.t()) + mMm, min=0.0)
                        min_d, _ = torch.min(dist_sq, dim=1, keepdim=True)
                        gate = torch.sigmoid(-model.dist_scale * (min_d - model.dist_center))
                        ev = raw_ev * gate
                        alpha = ev + 1.0
                        S = torch.sum(alpha, dim=1, keepdim=True)
                        probs = alpha / S
                        _ = model.num_classes / S.squeeze(1)
                        _ = torch.max(probs, dim=1)
                        t1 = time.perf_counter()
                        t_vec.append((t1 - t0) * 1000.0)
                    vec_mahal_ms = round(float(np.mean(t_vec)), 4)

                decomp[f"B{bs}"] = {
                    "backbone_ms": round(float(np.mean(t_bb)), 4),
                    "classifier_ms": round(float(np.mean(t_clf)), 4),
                    "uq_gate_or_entropy_ms": round(float(np.mean(t_uq)), 4),
                    "vectorized_mahalanobis_uq_ms": vec_mahal_ms,
                }

    results["decomposition"] = decomp
    return results


def train_mvp_edl_and_finetune(
    train_subset: Subset,
    conv_channels: Tuple[int, int, int],
    hidden_dim: int,
    num_classes: int = 5,
    base_epochs: int = 30,
    ft_epochs: int = 20,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[EvidentialClassifier1D, FineTunedEvidentialClassifier1D, dict]:
    """Trains Baseline EDL and Fine-Tuned EDL on MVP dataset while accurately timing every stage."""
    torch.manual_seed(42)
    np.random.seed(42)
    g = torch.Generator().manual_seed(42)
    train_loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, generator=g)

    # 1. Train Baseline EDL
    base_model = EvidentialClassifier1D(
        in_channels=10,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        conv_channels=conv_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=1.5e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=base_epochs, eta_min=1e-5)

    t0 = time.perf_counter()
    for epoch in range(1, base_epochs + 1):
        base_model.train()
        for b in train_loader:
            x, y = b["data"].to(device), b["label"].to(device)
            optimizer.zero_grad()
            ev = base_model(x)
            loss, _, _ = edl_loss(ev, y, epoch=epoch, num_classes=num_classes, annealing_epochs=10)
            loss.backward()
            optimizer.step()
        scheduler.step()
    base_train_sec = time.perf_counter() - t0
    base_model.eval()

    # 2. Fine-Tune Classifier + Calibrate Mahalanobis Density Gate
    ft_base = EvidentialClassifier1D(
        in_channels=10,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        conv_channels=conv_channels,
    ).to(device)
    ft_base.load_state_dict(copy.deepcopy(base_model.state_dict()))

    t_ft0 = time.perf_counter()
    for p in ft_base.features.parameters():
        p.requires_grad = False

    ft_opt = torch.optim.AdamW(ft_base.classifier.parameters(), lr=5e-4, weight_decay=1e-4)
    ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=ft_epochs, eta_min=1e-5)

    # Extract clean features & compute Mahalanobis density gate
    ft_base.eval()
    tr_f, tr_y = [], []
    with torch.no_grad():
        for b in DataLoader(train_subset, batch_size=64, shuffle=False):
            tr_f.append(ft_base.features(b["data"].to(device)).squeeze(-1))
            tr_y.append(b["label"].to(device))
    tr_f = torch.cat(tr_f, dim=0)
    tr_y = torch.cat(tr_y, dim=0)
    feat_dim = tr_f.shape[1]

    # Note: on MVP (N=341), when feat_dim=218, shrinkage regularization ensures well-conditioned cov
    cov_reg = 1e-3 if feat_dim <= 128 else 5e-3
    means = torch.stack([tr_f[tr_y == i].mean(dim=0) for i in range(num_classes)])
    centered = torch.cat([tr_f[tr_y == i] - means[i] for i in range(num_classes)], dim=0)
    cov = torch.mm(centered.t(), centered) / max(1, len(tr_f) - num_classes) + cov_reg * torch.eye(feat_dim, device=device)
    inv_cov = torch.inverse(cov)

    with torch.no_grad():
        diff = tr_f.unsqueeze(1) - means.unsqueeze(0)
        d_tr = torch.min(torch.sum(torch.matmul(diff, inv_cov) * diff, dim=-1), dim=1)[0].cpu().numpy()
    dist_center = float(np.percentile(d_tr, 95.0))
    dist_scale = 0.030 if feat_dim <= 128 else 0.018

    for epoch in range(1, ft_epochs + 1):
        ft_base.classifier.train()
        for b in train_loader:
            x_clean, y = b["data"].to(device), b["label"].to(device)
            ev_clean = ft_base(x_clean)
            l_id, _, _ = edl_loss(ev_clean, y, epoch=15, num_classes=num_classes)
            y_oh = F.one_hot(y, num_classes).float()
            true_ev = torch.sum(ev_clean * y_oh, dim=1)
            l_margin = torch.mean(F.relu(80.0 - true_ev))

            x_noise = apply_gaussian_noise(x_clean, 1.5)
            x_drop = apply_sensor_dropout(x_clean, 0.7, mode="channel")
            x_bias = apply_multiplicative_bias(x_clean, 1.0)
            x_rand = torch.randn_like(x_clean) * 3.0
            ev_ood = ft_base(torch.cat([x_noise, x_drop, x_bias, x_rand], dim=0))
            l_ood = torch.mean(torch.sum(ev_ood, dim=1))

            loss = l_id + 0.015 * l_margin + 0.01 * l_ood
            ft_opt.zero_grad()
            loss.backward()
            ft_opt.step()
        ft_sched.step()

    for p in ft_base.parameters():
        p.requires_grad = True
    ft_base.eval()

    ft_model = FineTunedEvidentialClassifier1D(
        base_model=ft_base,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        dist_center=dist_center,
        dist_scale=dist_scale,
        conv_channels=conv_channels,
    ).to(device)
    ft_model.set_density_parameters(means, inv_cov, dist_center, dist_scale)
    ft_model.eval()
    ft_only_sec = time.perf_counter() - t_ft0

    timings = {
        "base_train_sec": round(base_train_sec, 4),
        "base_ms_per_epoch": round(base_train_sec / base_epochs * 1000.0, 2),
        "finetune_only_sec": round(ft_only_sec, 4),
        "finetune_total_sec": round(base_train_sec + ft_only_sec, 4),
        "base_epochs": base_epochs,
        "ft_epochs": ft_epochs,
        "cov_reg": cov_reg,
        "dist_center": round(dist_center, 2),
        "dist_scale": dist_scale,
    }
    return base_model, ft_model, timings


def train_mvp_ensemble(
    train_subset: Subset,
    conv_channels: Tuple[int, int, int],
    hidden_dim: int,
    num_classes: int = 5,
    num_members: int = 3,
    epochs: int = 30,
    batch_size: int = 32,
    device: torch.device = torch.device("cpu"),
) -> Tuple[DeepEnsembleCNN, dict]:
    """Trains M=3 Deep Ensemble on MVP dataset while timing per-member and total compute."""
    ensemble = DeepEnsembleCNN(
        num_members=num_members,
        in_channels=10,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        conv_channels=conv_channels,
    ).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)
    member_seeds = [101, 202, 303][:num_members]
    member_times = []

    t0 = time.perf_counter()
    for m_idx, member in enumerate(ensemble.members):
        seed = member_seeds[m_idx]
        torch.manual_seed(seed)
        np.random.seed(seed)
        g = torch.Generator().manual_seed(seed)
        loader = DataLoader(train_subset, batch_size=batch_size, shuffle=True, generator=g)

        optimizer = torch.optim.AdamW(member.parameters(), lr=1.5e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        mt0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            member.train()
            for b in loader:
                x, y = b["data"].to(device), b["label"].to(device)
                optimizer.zero_grad()
                loss = criterion(member(x), y)
                loss.backward()
                optimizer.step()
            scheduler.step()
        member_times.append(round(time.perf_counter() - mt0, 4))

    ensemble.set_temperature(1.25)
    ensemble.eval()
    total_sec = time.perf_counter() - t0
    timings = {
        "total_train_sec": round(total_sec, 4),
        "per_member_sec": member_times,
        "ms_per_epoch_all_members": round(total_sec / epochs * 1000.0, 2),
        "epochs_per_member": epochs,
    }
    return ensemble, timings


def evaluate_mvp_quality(model: nn.Module, test_loader: DataLoader, device: torch.device) -> dict:
    """Evaluates clean accuracy, calibration (ECE, Brier, U-Ratio), and 5-scenario OOD AUROC."""
    model.eval()
    torch.manual_seed(42)
    np.random.seed(42)

    y_true, y_pred, probs_l, u_clean_l = [], [], [], []
    with torch.no_grad():
        for b in test_loader:
            out = model.predict_with_uncertainty(b["data"].to(device))
            y_true.extend(b["label"].numpy())
            y_pred.extend(out["preds"].cpu().numpy())
            probs_l.extend(out["probs"].cpu().numpy())
            u_clean_l.extend(out["uncertainty"].cpu().numpy())

    y_true = np.array(y_true)
    y_pred = np.array(y_pred)
    probs = np.array(probs_l)
    u_clean = np.array(u_clean_l)
    corr = (y_pred == y_true)

    ood_scenarios = {
        "Sensor Dropout (70%)": lambda x: apply_sensor_dropout(x, 0.7, mode="channel"),
        "Multiplicative Bias (100%)": lambda x: apply_multiplicative_bias(x, 1.0),
        "Severe Gaussian Noise (180%)": lambda x: apply_gaussian_noise(x, 1.8),
        "Random Sensor Noise": lambda x: torch.randn_like(x) * 3.0,
        "Mixed Multi-Fault": lambda x: apply_sensor_dropout(apply_gaussian_noise(x, 1.0), 0.5, mode="channel"),
    }
    ood_us, ood_aucs = [], []
    for _, fn in ood_scenarios.items():
        torch.manual_seed(42)
        u_o = []
        with torch.no_grad():
            for b in test_loader:
                u_o.extend(model.predict_with_uncertainty(fn(b["data"].to(device)))["uncertainty"].cpu().numpy())
        u_o = np.array(u_o)
        ood_us.append(float(np.mean(u_o)))
        yb = np.concatenate([np.zeros(len(u_clean)), np.ones(len(u_o))])
        sb = np.concatenate([u_clean, u_o])
        fpr, tpr, _ = roc_curve(yb, sb)
        ood_aucs.append(float(auc(fpr, tpr)))

    u_ok = float(np.mean(u_clean[corr])) if np.any(corr) else 0.0
    u_err = float(np.mean(u_clean[~corr])) if np.any(~corr) else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "ece": round(float(compute_ece(probs, y_true)), 4),
        "brier": round(float(compute_brier_score(probs, y_true, 5)), 4),
        "mean_uncertainty_clean": round(float(np.mean(u_clean)), 4),
        "uncertainty_ratio": round(float(u_err / (u_ok + 1e-8)), 2),
        "avg_ood_uncertainty": round(float(np.mean(ood_us)), 4),
        "avg_ood_auroc": round(float(np.mean(ood_aucs)), 4),
    }


def generate_mvp_iso_param_plots(records: List[dict], output_path: str = "plots/compute/iso_param_compute_mvp.png"):
    """Generates a 6-panel figure comparing iso-parameter compute time & cost on MVP."""
    fig, axes = plt.subplots(2, 3, figsize=(21, 12))

    labels = [r["short_label"] for r in records]
    x = np.arange(len(records))
    colors = ["#7570b3", "#1f77b4", "#ff7f0e", "#9e9ac8", "#08519c", "#d95f02"]

    # (A) Real-Time Streaming Inference Latency (B=1, predict_with_uncertainty vs forward)
    ax = axes[0, 0]
    w = 0.36
    fwd_b1 = [r["inference"]["B1"]["forward_mean_ms"] for r in records]
    uq_b1 = [r["inference"]["B1"]["uq_mean_ms"] for r in records]
    r1 = ax.bar(x - w / 2, fwd_b1, w, label="Raw forward() (ms)", color="#a6cee3", edgecolor="black")
    r2 = ax.bar(x + w / 2, uq_b1, w, label="Full predict_with_uncertainty() (ms)", color="#1f78b4", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(A) Real-Time Single-Window Latency (B=1) at Equal Params", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Mean Latency (ms / window)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for rect in r2:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (B) Per-Sample Latency Scaling Across Batch Sizes (B=1, B=16, B=64)
    ax = axes[0, 1]
    b1_ps = [r["inference"]["B1"]["uq_per_sample_ms"] for r in records]
    b16_ps = [r["inference"]["B16"]["uq_per_sample_ms"] for r in records]
    b64_ps = [r["inference"]["B64"]["uq_per_sample_ms"] for r in records]
    w3 = 0.27
    ax.bar(x - w3, b1_ps, w3, label="B=1 (Streaming)", color="#1f77b4", edgecolor="black")
    ax.bar(x, b16_ps, w3, label="B=16 (Mini-Batch)", color="#2ca02c", edgecolor="black")
    ax.bar(x + w3, b64_ps, w3, label="B=64 (Batched)", color="#ff7f0e", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(B) Per-Sample UQ Compute Time Across Batch Sizes", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Latency per Window (ms / sample)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # (C) Stacked Layer-Wise MFLOPs Breakdown (Explaining Iso-Param FLOP Asymmetry)
    ax = axes[0, 2]
    c1 = np.array([r["macs_breakdown"]["conv1_macs"] * 2 / 1e6 for r in records])
    c2 = np.array([r["macs_breakdown"]["conv2_macs"] * 2 / 1e6 for r in records])
    c3 = np.array([r["macs_breakdown"]["conv3_macs"] * 2 / 1e6 for r in records])
    fc = np.array([r["macs_breakdown"]["classifier_linear_macs"] * 2 / 1e6 for r in records])
    mh = np.array([r["macs_breakdown"]["mahalanobis_gate_macs"] * 2 / 1e6 for r in records])
    ax.bar(x, c1, 0.55, label="Conv1 (10 -> c1, L=100)", color="#1b9e77", edgecolor="black")
    ax.bar(x, c2, 0.55, bottom=c1, label="Conv2 (c1 -> c2, L=50)", color="#d95f02", edgecolor="black")
    ax.bar(x, c3, 0.55, bottom=c1 + c2, label="Conv3 (c2 -> c3, L=25)", color="#7570b3", edgecolor="black")
    ax.bar(x, fc + mh, 0.55, bottom=c1 + c2 + c3, label="FC + Mahalanobis Gate", color="#e7298a", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(C) Layer-Wise MFLOPs Breakdown at Identical Parameter Count", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("MFLOPs per 1.0s Window", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8, frameon=True)
    for idx_i, tot in enumerate(c1 + c2 + c3 + fc + mh):
        ax.annotate(f"{tot:.2f}", xy=(idx_i, tot), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (D) Micro-Stage Latency Decomposition at B=1 (Backbone vs. Classifier vs. UQ Overhead)
    ax = axes[1, 0]
    bb = np.array([r["inference"]["decomposition"]["B1"]["backbone_ms"] for r in records])
    cl = np.array([r["inference"]["decomposition"]["B1"]["classifier_ms"] for r in records])
    uq = np.array([r["inference"]["decomposition"]["B1"]["uq_gate_or_entropy_ms"] for r in records])
    ax.bar(x, bb, 0.55, label="1D-CNN Backbone(s)", color="#377eb8", edgecolor="black")
    ax.bar(x, cl, 0.55, bottom=bb, label="Classifier Head(s)", color="#4daf4a", edgecolor="black")
    ax.bar(x, uq, 0.55, bottom=bb + cl, label="UQ Math / Density Gate / Entropy", color="#e41a1c", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(D) B=1 Latency Decomposition: Backbone vs. UQ Post-Processing", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Latency Component (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)

    # (E) Training Wall-Clock Time Comparison on MVP (341 Train Windows)
    ax = axes[1, 1]
    tr_times = [r["train_time_sec"] for r in records]
    bars = ax.bar(x, tr_times, 0.55, color=colors, edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(E) MVP Training Compute Time (30 Base / +20 FT vs. 3x30 Ens)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Total Training Time (seconds)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    for rect in bars:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}s", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (F) Iso-Parameter Quality vs. Speed Trade-off (Clean Acc & OOD AUROC)
    ax = axes[1, 2]
    accs = [r["quality"]["accuracy"] * 100 for r in records]
    aurocs = [r["quality"]["avg_ood_auroc"] * 100 for r in records]
    ax.bar(x - w / 2, accs, w, label="MVP Clean Accuracy (%)", color="#2ca02c", edgecolor="black")
    ax.bar(x + w / 2, aurocs, w, label="MVP OOD AUROC (%)", color="#984ea3", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(F) MVP Quality at Equal Parameters: Clean Acc vs. OOD AUROC", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Score (%)", fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    plt.tight_layout()
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, dpi=160)
    plt.close(fig)
    print(f"Saved MVP iso-parameter compute plot to: {output_path}")


def main():
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 105)
    print("  PHASE 1 (MVP): ISO-PARAMETER COMPUTATIONAL COST STUDY — EDL vs. 3-CNN DEEP ENSEMBLE")
    print("=" * 105)

    dataset = HuskyDataset(
        data_dir="data/borealtc",
        window_size=100,
        step_size=50,
        channels_first=True,
        allowed_runs_per_terrain=MVP_RUNS,
    )
    all_labels = [w[1] for w in dataset.windows]
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), test_size=0.20, random_state=42, stratify=all_labels
    )
    train_subset = Subset(dataset, train_idx)
    test_subset = Subset(dataset, test_idx)
    test_loader = DataLoader(test_subset, batch_size=32, shuffle=False)
    print(f"Loaded MVP Dataset: {len(dataset)} windows ({len(train_subset)} Train / {len(test_subset)} Test) on device={device}")

    records = []
    csv_rows = []

    for regime_name, cfg in REGIME_CONFIGS.items():
        print(f"\n--- REGIME: {regime_name} Parameters (Exact Target = {cfg['target_params']:,}) ---")
        base_edl, ft_edl, edl_timings = train_mvp_edl_and_finetune(
            train_subset=train_subset,
            conv_channels=cfg["edl_conv"],
            hidden_dim=cfg["edl_hidden"],
            device=device,
        )
        ens_model, ens_timings = train_mvp_ensemble(
            train_subset=train_subset,
            conv_channels=cfg["ens_conv"],
            hidden_dim=cfg["ens_hidden"],
            device=device,
        )

        # Verify strict parameter parity (diff == 0)
        p_base = count_parameters(base_edl)["total_parameters"]
        p_ft = count_parameters(ft_edl)["total_parameters"]
        p_ens = count_parameters(ens_model)["total_parameters"]
        assert p_base == p_ft == p_ens == cfg["target_params"], (
            f"Parameter mismatch in {regime_name}: EDL={p_base}, FT-EDL={p_ft}, Ens={p_ens}"
        )
        print(f"  [VERIFIED] Exact Iso-Parameter Parity: EDL = {p_base:,} | FT-EDL = {p_ft:,} | 3-CNN Ensemble = {p_ens:,} (0.000% diff)")

        models_spec = [
            (f"Baseline EDL ({regime_name})", f"Base EDL\n({regime_name})", "Baseline_EDL", base_edl, edl_timings["base_train_sec"], edl_timings),
            (f"Fine-Tuned EDL ({regime_name})", f"FT-EDL\n({regime_name})", "FineTuned_EDL", ft_edl, edl_timings["finetune_total_sec"], edl_timings),
            (f"3-CNN Ensemble ({regime_name})", f"3-CNN Ens\n({regime_name})", "DeepEnsemble_3CNN", ens_model, ens_timings["total_train_sec"], ens_timings),
        ]

        for name, short_lbl, m_type, model, tr_sec, t_info in models_spec:
            p_stats = count_parameters(model)
            macs_bd = compute_layerwise_macs(model, (1, 10, 100))
            inf_stats = benchmark_inference_detailed(model, device=device)
            qual_stats = evaluate_mvp_quality(model, test_loader, device=device)

            rec = {
                "regime": regime_name,
                "name": name,
                "short_label": short_lbl,
                "model_type": m_type,
                "train_time_sec": tr_sec,
                "train_details": t_info,
                "parameters": p_stats,
                "macs_breakdown": macs_bd,
                "inference": inf_stats,
                "quality": qual_stats,
            }
            records.append(rec)

            b1 = inf_stats["B1"]
            b64 = inf_stats["B64"]
            dc1 = inf_stats["decomposition"]["B1"]
            csv_rows.append(
                {
                    "regime": regime_name,
                    "model_name": name,
                    "total_params": p_stats["total_parameters"],
                    "buffer_elements": p_stats["buffer_elements"],
                    "size_kb": p_stats["model_size_kb"],
                    "mflops_per_win": macs_bd["mflops"],
                    "conv1_mflops": round(macs_bd["conv1_macs"] * 2 / 1e6, 4),
                    "mahal_mflops": round(macs_bd["mahalanobis_gate_macs"] * 2 / 1e6, 4),
                    "train_time_sec": tr_sec,
                    "b1_forward_ms": b1["forward_mean_ms"],
                    "b1_uq_mean_ms": b1["uq_mean_ms"],
                    "b1_uq_p95_ms": b1["uq_p95_ms"],
                    "b1_throughput_win_s": b1["throughput_win_per_sec"],
                    "b1_backbone_ms": dc1["backbone_ms"],
                    "b1_uq_math_ms": dc1["uq_gate_or_entropy_ms"],
                    "b1_vec_mahal_ms": dc1.get("vectorized_mahalanobis_uq_ms"),
                    "b64_uq_per_sample_ms": b64["uq_per_sample_ms"],
                    "b64_throughput_win_s": b64["throughput_win_per_sec"],
                    "clean_acc": qual_stats["accuracy"],
                    "ece": qual_stats["ece"],
                    "brier": qual_stats["brier"],
                    "ood_uncertainty": qual_stats["avg_ood_uncertainty"],
                    "ood_auroc": qual_stats["avg_ood_auroc"],
                }
            )

    # Print Comprehensive Summary Table
    print("\n" + "=" * 124)
    print("  MVP ISO-PARAMETER COMPUTE COMPARISON TABLE (EXACT 0-PARAM DIFFERENCE WITHIN EACH REGIME)")
    print("=" * 124)
    print(
        f"{'Model (Regime)':<26} | {'Params':<8} | {'MFLOPs':<7} | {'Train(s)':<8} | {'B1 Fwd':<8} | "
        f"{'B1 UQ(ms)':<9} | {'B1 P95':<7} | {'B64 /win':<8} | {'B1 Tput':<8} | {'Acc(%)':<7} | {'OOD AUC':<7}"
    )
    print("-" * 124)
    for r in records:
        b1 = r["inference"]["B1"]
        b64 = r["inference"]["B64"]
        q = r["quality"]
        print(
            f"{r['name']:<26} | {r['parameters']['total_parameters']:>8,} | {r['macs_breakdown']['mflops']:<7.3f} | "
            f"{r['train_time_sec']:<8.2f} | {b1['forward_mean_ms']:<8.4f} | {b1['uq_mean_ms']:<9.4f} | "
            f"{b1['uq_p95_ms']:<7.4f} | {b64['uq_per_sample_ms']:<8.4f} | {b1['throughput_win_per_sec']:>8,.0f} | "
            f"{q['accuracy']*100:>6.2f}% | {q['avg_ood_auroc']:<7.4f}"
        )
    print("=" * 124)

    # Print Key Ratios & Insights Informing Full-Scale
    print("\n--- KEY MVP COMPUTE RATIOS (DEEP ENSEMBLE vs. ISO-PARAMETER EDL) ---")
    for regime_name in ["45.7K", "137.0K"]:
        r_base = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "Baseline_EDL")
        r_ft = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "FineTuned_EDL")
        r_ens = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "DeepEnsemble_3CNN")

        b1_ens_vs_base = r_ens["inference"]["B1"]["uq_mean_ms"] / r_base["inference"]["B1"]["uq_mean_ms"]
        b1_ens_vs_ft = r_ens["inference"]["B1"]["uq_mean_ms"] / r_ft["inference"]["B1"]["uq_mean_ms"]
        b64_ens_vs_ft = r_ens["inference"]["B64"]["uq_per_sample_ms"] / r_ft["inference"]["B64"]["uq_per_sample_ms"]
        flop_ratio = r_ens["macs_breakdown"]["mflops"] / r_base["macs_breakdown"]["mflops"]
        tr_ratio_base = r_ens["train_time_sec"] / r_base["train_time_sec"]
        tr_ratio_ft = r_ens["train_time_sec"] / r_ft["train_time_sec"]
        dc_ft_b1 = r_ft["inference"]["decomposition"]["B1"]
        print(f"  [{regime_name} Regime]")
        print(f"    • MFLOPs Ratio (Ens / Base EDL)              : {flop_ratio:.2f}x ({r_ens['macs_breakdown']['mflops']:.3f} vs {r_base['macs_breakdown']['mflops']:.3f} MFLOPs)")
        print(f"    • B=1 Streaming UQ Latency (Ens / Base EDL)  : {b1_ens_vs_base:.2f}x ({r_ens['inference']['B1']['uq_mean_ms']:.3f} vs {r_base['inference']['B1']['uq_mean_ms']:.3f} ms)")
        print(f"    • B=1 Streaming UQ Latency (Ens / FT-EDL)    : {b1_ens_vs_ft:.2f}x ({r_ens['inference']['B1']['uq_mean_ms']:.3f} vs {r_ft['inference']['B1']['uq_mean_ms']:.3f} ms)")
        print(f"    • B=64 Batched UQ Latency (Ens / FT-EDL)     : {b64_ens_vs_ft:.2f}x ({r_ens['inference']['B64']['uq_per_sample_ms']:.4f} vs {r_ft['inference']['B64']['uq_per_sample_ms']:.4f} ms/win)")
        print(f"    • Training Time Ratio (Ens / Base EDL)       : {tr_ratio_base:.2f}x ({r_ens['train_time_sec']:.2f}s vs {r_base['train_time_sec']:.2f}s)")
        print(f"    • Training Time Ratio (Ens / FT-EDL Total)   : {tr_ratio_ft:.2f}x ({r_ens['train_time_sec']:.2f}s vs {r_ft['train_time_sec']:.2f}s)")
        print(f"    • FT-EDL Mahalanobis Gate B=1 (3D vs Vec)    : {dc_ft_b1['uq_gate_or_entropy_ms']:.4f} ms vs {dc_ft_b1['vectorized_mahalanobis_uq_ms']:.4f} ms")

    Path("metrics/compute").mkdir(parents=True, exist_ok=True)
    with open("metrics/compute/iso_param_compute_mvp.json", "w") as f:
        json.dump(
            {
                "dataset": "MVP (10 runs, 427 windows: 341 train / 86 test)",
                "device": str(device),
                "regimes": REGIME_CONFIGS,
                "results": records,
            },
            f,
            indent=2,
        )
    pd.DataFrame(csv_rows).to_csv("metrics/compute/iso_param_compute_mvp_summary.csv", index=False)
    print("\nSaved MVP iso-parameter metrics to: metrics/compute/iso_param_compute_mvp.json & metrics/compute/iso_param_compute_mvp_summary.csv")

    generate_mvp_iso_param_plots(records)


if __name__ == "__main__":
    main()
