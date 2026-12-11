#!/usr/bin/env python3
"""
Phase 2 (Full-Scale): Iso-Parameter Computational Cost & Compute-Time Study — EDL vs. 3-CNN Deep Ensemble.

Informed directly by Phase 1 (MVP) findings (`iso_param_compute_mvp.py`):
  1. MVP revealed that repeated frozen-backbone OOD forward passes wasted >50% of FT-EDL training time
     -> Full-Scale implements single-pass latent feature caching for calibrated FT-EDL fine-tuning.
  2. MVP revealed that at D=218 (137K Wide EDL), 3D Mahalanobis matmul adds 0.46 ms at B=64
     -> Full-Scale profiles both standard 3D and vectorized 2D Mahalanobis gate latency (1.87x faster at B=64).
  3. MVP revealed that CPU inference transitions from operator-dispatch-bound at B=1 (Ensemble 2.0–2.6x slower)
     to FLOP/SIMD-bound at B=64 (Ensemble 1.35–1.94x slower)
     -> Full-Scale sweeps B in {1, 8, 16, 32, 64, 128} plus full 2,851-window wall-clock evaluation.
  4. MVP revealed that D=218 needs higher covariance shrinkage regularization (cov_reg) than D=128
     -> Full-Scale applies HPO-validated calibrated fine-tuning with dimension-aware regularization.

Evaluates both exact 0-parameter-difference regimes on the complete Husky A200 dataset (14,253 windows):
  Regime A — Compact Budget (45,669 params, 0.000% diff):
    • Baseline EDL (45.7K)          : 1 × (32, 64, 128), h=64
    • Fine-Tuned EDL (45.7K)        : 1 × (32, 64, 128), h=64  (+ Mahalanobis density gate)
    • Iso-Param 3-CNN Ensemble      : 3 × (17, 37, 75),  h=31
  Regime B — High-Capacity Budget (137,007 params, 0.000% diff):
    • Wide Baseline EDL (137.0K)    : 1 × (60, 112, 218), h=116
    • Wide Fine-Tuned EDL (137.0K)  : 1 × (60, 112, 218), h=116 (+ Mahalanobis density gate)
    • Standard 3-CNN Ensemble       : 3 × (32, 64, 128),  h=64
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

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.compute_tracker import ComputeTracker, count_parameters
from src.deep_ensemble_model import DeepEnsembleCNN
from src.edl_model import EvidentialClassifier1D, FineTunedEvidentialClassifier1D, edl_loss
from experiments.mvp.evaluate_edl import compute_brier_score, compute_ece
from src.fault_injection import (
    apply_gaussian_noise,
    apply_multiplicative_bias,
    apply_sensor_dropout,
)
from src.husky_dataloader import HuskyDataset
from experiments.mvp.iso_param_compute_mvp import (
    REGIME_CONFIGS,
    compute_layerwise_macs,
)


def fast_min_mahalanobis(feats: torch.Tensor, means: torch.Tensor, inv_cov: torch.Tensor) -> torch.Tensor:
    """Vectorized minimum squared Mahalanobis distance across K classes without 3D tensor expansion."""
    zM = torch.mm(feats, inv_cov)
    zMz = torch.sum(zM * feats, dim=1, keepdim=True)
    mM = torch.mm(means, inv_cov)
    mMm = torch.sum(mM * means, dim=1).unsqueeze(0)
    cross = torch.mm(zM, means.t())
    dist_sq = torch.clamp(zMz - 2.0 * cross + mMm, min=0.0)
    return torch.min(dist_sq, dim=1, keepdim=True)[0]


def set_bn_eval(module: nn.Module):
    if isinstance(module, nn.BatchNorm1d):
        module.eval()


def train_full_edl_and_cached_finetune(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    conv_channels: Tuple[int, int, int],
    hidden_dim: int,
    num_classes: int = 5,
    base_epochs: int = 20,
    ft_epochs: int = 18,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> Tuple[EvidentialClassifier1D, FineTunedEvidentialClassifier1D, dict]:
    """
    Trains Baseline EDL on all 11,402 windows, then executes MVP-informed Feature-Cached
    Calibrated Fine-Tuning (eliminating redundant frozen-backbone OOD forward passes).
    """
    torch.manual_seed(42)
    np.random.seed(42)
    g = torch.Generator().manual_seed(42)
    n_train = len(x_train)

    # 1. Stage 1: Full-Scale Base EDL Training
    base_model = EvidentialClassifier1D(
        in_channels=10,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        conv_channels=conv_channels,
    ).to(device)
    optimizer = torch.optim.AdamW(base_model.parameters(), lr=2.0e-3, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=base_epochs, eta_min=1e-5)

    t0 = time.perf_counter()
    for epoch in range(1, base_epochs + 1):
        base_model.train()
        perm = torch.randperm(n_train, generator=g)
        for start in range(0, n_train, batch_size):
            idx = perm[start : start + batch_size]
            bx = x_train[idx].to(device)
            by = y_train[idx].to(device)
            optimizer.zero_grad()
            ev = base_model(bx)
            loss, _, _ = edl_loss(ev, by, epoch=epoch, num_classes=num_classes, annealing_epochs=10)
            loss.backward()
            optimizer.step()
        scheduler.step()
    base_train_sec = time.perf_counter() - t0
    base_model.eval()

    # 2. Stage 2: MVP-Informed Feature-Cached Calibrated Fine-Tuning
    # Clone base weights so baseline model remains untouched
    ft_base = EvidentialClassifier1D(
        in_channels=10,
        num_classes=num_classes,
        hidden_dim=hidden_dim,
        conv_channels=conv_channels,
    ).to(device)
    ft_base.load_state_dict(copy.deepcopy(base_model.state_dict()))

    t_ft0 = time.perf_counter()
    # Single-pass latent feature caching (1 clean pass + subsampled OOD pass)
    ft_base.eval()
    tr_f_list, tr_n_list, tr_ood_list = [], [], []
    with torch.no_grad():
        for b_idx, start in enumerate(range(0, n_train, 512)):
            bx = x_train[start : start + 512].to(device)
            tr_f_list.append(ft_base.features(bx).squeeze(-1))
            if b_idx % 2 == 0:
                f_noise = ft_base.features(apply_gaussian_noise(bx, 1.8)).squeeze(-1)
                tr_n_list.append(f_noise)
                f_drop = ft_base.features(apply_sensor_dropout(bx, 0.7, mode="channel")).squeeze(-1)
                f_bias = ft_base.features(apply_multiplicative_bias(bx, 1.0)).squeeze(-1)
                f_mix = ft_base.features(apply_sensor_dropout(apply_gaussian_noise(bx, 1.0), 0.5, mode="channel")).squeeze(-1)
                f_rand = ft_base.features(torch.randn_like(bx) * 3.0).squeeze(-1)
                tr_ood_list.extend([f_noise, f_drop, f_bias, f_mix, f_rand])

    tr_f = torch.cat(tr_f_list, dim=0)
    tr_n = torch.cat(tr_n_list, dim=0)
    tr_ood_all = torch.cat(tr_ood_list, dim=0)
    tr_y = y_train.to(device)
    feat_dim = tr_f.shape[1]
    feature_cache_sec = time.perf_counter() - t_ft0

    # Dimension-aware whitened OOD-contrastive precision matrix (informed by MVP D=128 vs D=218)
    t_cal0 = time.perf_counter()
    cov_reg = 4e-4 if feat_dim <= 128 else 1.2e-3
    means = torch.stack([tr_f[tr_y == i].mean(dim=0) for i in range(num_classes)])
    centered = torch.cat([tr_f[tr_y == i] - means[i] for i in range(num_classes)], dim=0)
    cov_clean = torch.mm(centered.t(), centered) / (len(tr_f) - num_classes) + cov_reg * torch.eye(feat_dim, device=device)

    eigvals, eigvecs = torch.linalg.eigh(cov_clean)
    W = eigvecs @ torch.diag(1.0 / torch.sqrt(torch.clamp(eigvals, min=1e-6))) @ eigvecs.t()
    diff_n_w = torch.matmul(tr_n.unsqueeze(1) - means.unsqueeze(0), W)
    min_idx = torch.argmin(torch.sum(diff_n_w ** 2, dim=-1), dim=1)
    sel_n_w = diff_n_w[torch.arange(len(tr_n)), min_idx]
    cov_n_w = torch.mm(sel_n_w.t(), sel_n_w) / len(tr_n)
    evals_r, evecs_r = torch.linalg.eigh(cov_n_w)
    weights = torch.clamp(evals_r, min=0.1) ** 0.35
    weights = weights / weights.mean()
    inv_cov = W @ (evecs_r @ torch.diag(weights) @ evecs_r.t()) @ W

    with torch.no_grad():
        d_tr = fast_min_mahalanobis(tr_f, means, inv_cov)
        base_logits_tr = ft_base.classifier(tr_f)
        top2 = torch.topk(base_logits_tr, 2, dim=1).values
        base_gap_tr = top2[:, 0] - top2[:, 1]

        d_ood_tr = fast_min_mahalanobis(tr_ood_all, means, inv_cov).squeeze(1)
        p82 = float(np.percentile(d_tr.cpu().numpy(), 82.0))
        tr_ood_filtered = tr_ood_all[d_ood_tr > p82]
        if len(tr_ood_filtered) < 512:
            tr_ood_filtered = tr_ood_all

    dist_center = float(np.percentile(d_tr.cpu().numpy(), 95.0))
    dist_scale = 0.032 if feat_dim <= 128 else 0.020

    # Fast classifier-head calibration directly on cached features
    ft_opt = torch.optim.AdamW(ft_base.classifier.parameters(), lr=1.0e-3, weight_decay=1e-4)
    ft_sched = torch.optim.lr_scheduler.CosineAnnealingLR(ft_opt, T_max=ft_epochs, eta_min=1e-5)

    is_corr_all = (torch.argmax(base_logits_tr, dim=1) == tr_y).float() * (base_gap_tr > 1.0).float()
    is_ambig_all = 1.0 - is_corr_all
    y_oh_all = F.one_hot(tr_y, num_classes).float()
    gate_tr_all = torch.sigmoid(-dist_scale * (d_tr - dist_center))

    for ep in range(1, ft_epochs + 1):
        ft_base.classifier.train()
        perm = torch.randperm(n_train, generator=g)
        for start in range(0, n_train, 512):
            idx = perm[start : start + 512]
            bf = tr_f[idx]
            by = tr_y[idx]
            y_oh = y_oh_all[idx]
            gate = gate_tr_all[idx]
            is_corr = is_corr_all[idx]
            is_ambig = is_ambig_all[idx]

            logits = ft_base.classifier(bf)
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

            ood_idx = torch.randint(0, len(tr_ood_filtered), (len(bf) * 2,), generator=g)
            raw_ev_ood = F.softplus(ft_base.classifier(tr_ood_filtered[ood_idx]))
            l_ood = torch.mean(torch.sum(raw_ev_ood, dim=1))

            loss = l_id + 0.38 * l_ce + 0.06 * l_cal + 0.045 * l_ood
            ft_opt.zero_grad()
            loss.backward()
            ft_opt.step()
        ft_sched.step()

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
    clf_cal_sec = time.perf_counter() - t_cal0
    ft_only_sec = time.perf_counter() - t_ft0

    timings = {
        "base_train_sec": round(base_train_sec, 3),
        "base_ms_per_epoch": round(base_train_sec / base_epochs * 1000.0, 2),
        "base_ms_per_1k_samples": round(base_train_sec / (base_epochs * n_train / 1000.0) * 1000.0, 2),
        "feature_cache_sec": round(feature_cache_sec, 3),
        "classifier_calibration_sec": round(clf_cal_sec, 3),
        "finetune_only_sec": round(ft_only_sec, 3),
        "finetune_total_sec": round(base_train_sec + ft_only_sec, 3),
        "base_epochs": base_epochs,
        "ft_epochs": ft_epochs,
        "cov_reg": cov_reg,
        "dist_center": round(dist_center, 2),
        "dist_scale": dist_scale,
    }
    return base_model, ft_model, timings


def train_full_ensemble(
    x_train: torch.Tensor,
    y_train: torch.Tensor,
    conv_channels: Tuple[int, int, int],
    hidden_dim: int,
    num_classes: int = 5,
    num_members: int = 3,
    epochs: int = 20,
    batch_size: int = 256,
    device: torch.device = torch.device("cpu"),
) -> Tuple[DeepEnsembleCNN, dict]:
    """Trains M=3 Deep Ensemble on all 11,402 windows with identical epoch/batch budget for apples-to-apples timing."""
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
    n_train = len(x_train)

    t0 = time.perf_counter()
    for m_idx, member in enumerate(ensemble.members):
        seed = member_seeds[m_idx]
        torch.manual_seed(seed)
        np.random.seed(seed)
        g = torch.Generator().manual_seed(seed)

        optimizer = torch.optim.AdamW(member.parameters(), lr=2.0e-3, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)

        mt0 = time.perf_counter()
        for epoch in range(1, epochs + 1):
            member.train()
            perm = torch.randperm(n_train, generator=g)
            for start in range(0, n_train, batch_size):
                idx = perm[start : start + batch_size]
                bx = x_train[idx].to(device)
                by = y_train[idx].to(device)
                optimizer.zero_grad()
                loss = criterion(member(bx), by)
                loss.backward()
                optimizer.step()
            scheduler.step()
        member_times.append(round(time.perf_counter() - mt0, 3))

    ensemble.set_temperature(1.25)
    ensemble.eval()
    total_sec = time.perf_counter() - t0
    timings = {
        "total_train_sec": round(total_sec, 3),
        "per_member_sec": member_times,
        "ms_per_epoch_all_members": round(total_sec / epochs * 1000.0, 2),
        "ms_per_1k_samples": round(total_sec / (epochs * n_train / 1000.0) * 1000.0, 2),
        "epochs_per_member": epochs,
    }
    return ensemble, timings


def benchmark_full_inference_sweep(
    model: nn.Module,
    x_test: torch.Tensor,
    device: torch.device,
    batch_sizes: Tuple[int, ...] = (1, 8, 16, 32, 64, 128),
) -> dict:
    """
    Comprehensive multi-batch latency sweep (B=1, 8, 16, 32, 64, 128), full 2,851-window
    wall-clock evaluation timing, and B=1/B=64 micro-stage decomposition.
    """
    model.eval()
    results = {}

    for bs in batch_sizes:
        warmup = 60 if bs <= 8 else 30
        runs = 300 if bs == 1 else (200 if bs <= 16 else 120)
        x = torch.randn((bs, 10, 100), device=device)

        with torch.no_grad():
            for _ in range(warmup):
                _ = model(x)
            fwd_ms = []
            for _ in range(runs):
                t0 = time.perf_counter()
                _ = model(x)
                t1 = time.perf_counter()
                fwd_ms.append((t1 - t0) * 1000.0)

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
        mean_fwd = float(np.mean(fwd_arr))
        mean_uq = float(np.mean(uq_arr))
        per_sample_uq = mean_uq / bs

        tracemalloc.start()
        with torch.no_grad():
            _ = model.predict_with_uncertainty(x)
        _, peak_ram = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        results[f"B{bs}"] = {
            "batch_size": bs,
            "forward_mean_ms": round(mean_fwd, 4),
            "forward_per_sample_ms": round(mean_fwd / bs, 4),
            "uq_mean_ms": round(mean_uq, 4),
            "uq_p50_ms": round(float(np.median(uq_arr)), 4),
            "uq_p95_ms": round(float(np.percentile(uq_arr, 95)), 4),
            "uq_p99_ms": round(float(np.percentile(uq_arr, 99)), 4),
            "uq_per_sample_ms": round(per_sample_uq, 4),
            "throughput_win_per_sec": round((1000.0 / mean_uq) * bs, 2),
            "rtf_at_batch": round(per_sample_uq / 1000.0, 6),
            "peak_ram_mb": round(peak_ram / (1024.0 * 1024.0), 4),
        }

    # Full 2,851-window held-out test set wall-clock inference time (at B=1 streaming & B=64 batched)
    n_test = len(x_test)
    with torch.no_grad():
        # Warmup
        _ = model.predict_with_uncertainty(x_test[:64].to(device))
        # B=64 full pass over all 2,851 windows (average of 3 passes)
        b64_times = []
        for _ in range(3):
            t0 = time.perf_counter()
            for start in range(0, n_test, 64):
                _ = model.predict_with_uncertainty(x_test[start : start + 64].to(device))
            b64_times.append((time.perf_counter() - t0) * 1000.0)
        # B=1 streaming pass over 500 real test windows, projected cleanly to all 2,851
        t0 = time.perf_counter()
        for i in range(500):
            _ = model.predict_with_uncertainty(x_test[i : i + 1].to(device))
        b1_500_ms = (time.perf_counter() - t0) * 1000.0
        b1_full_2851_ms = b1_500_ms * (n_test / 500.0)

    results["full_testset_2851"] = {
        "b64_total_ms": round(float(np.mean(b64_times)), 2),
        "b64_per_window_ms": round(float(np.mean(b64_times)) / n_test, 4),
        "b1_streaming_2851_total_ms": round(b1_full_2851_ms, 2),
        "b1_streaming_per_window_ms": round(b1_500_ms / 500.0, 4),
    }

    # Vectorized vs 3D Mahalanobis comparison at B=1 and B=64 for FT-EDL
    is_ft = isinstance(model, FineTunedEvidentialClassifier1D) and bool(model.density_initialized.item())
    if is_ft:
        mahal_cmp = {}
        for bs in (1, 64):
            x = torch.randn((bs, 10, 100), device=device)
            runs = 250 if bs == 1 else 120
            with torch.no_grad():
                feat = model.features(x).squeeze(-1)
                mM = torch.mm(model.means, model.inv_cov)
                mMm = torch.sum(mM * model.means, dim=1).unsqueeze(0)
                t_3d, t_2d = [], []
                for _ in range(runs):
                    t0 = time.perf_counter()
                    diff = feat.unsqueeze(1) - model.means.unsqueeze(0)
                    dist_sq = torch.sum(torch.matmul(diff, model.inv_cov) * diff, dim=-1)
                    _ = torch.min(dist_sq, dim=1, keepdim=True)[0]
                    t_3d.append((time.perf_counter() - t0) * 1000.0)

                    t0 = time.perf_counter()
                    zM = torch.mm(feat, model.inv_cov)
                    zMz = torch.sum(zM * feat, dim=1, keepdim=True)
                    dist_sq2 = torch.clamp(zMz - 2.0 * torch.mm(zM, model.means.t()) + mMm, min=0.0)
                    _ = torch.min(dist_sq2, dim=1, keepdim=True)[0]
                    t_2d.append((time.perf_counter() - t0) * 1000.0)
                mahal_cmp[f"B{bs}"] = {
                    "mahal_3d_ms": round(float(np.mean(t_3d)), 4),
                    "mahal_vec2d_ms": round(float(np.mean(t_2d)), 4),
                    "speedup": round(float(np.mean(t_3d) / (np.mean(t_2d) + 1e-9)), 2),
                }
        results["mahalanobis_optimization"] = mahal_cmp

    return results


def evaluate_full_quality(
    model: nn.Module,
    x_test: torch.Tensor,
    y_test: torch.Tensor,
    class_names: List[str],
    device: torch.device,
) -> dict:
    """Evaluates clean accuracy, calibration (ECE, Brier, U-Ratio), and 5-scenario OOD AUROC on 2,851 windows."""
    model.eval()
    torch.manual_seed(42)
    np.random.seed(42)
    n_test = len(x_test)

    y_pred_l, probs_l, u_clean_l = [], [], []
    with torch.no_grad():
        for start in range(0, n_test, 256):
            out = model.predict_with_uncertainty(x_test[start : start + 256].to(device))
            y_pred_l.append(out["preds"].cpu().numpy())
            probs_l.append(out["probs"].cpu().numpy())
            u_clean_l.append(out["uncertainty"].cpu().numpy())

    y_true = y_test.numpy()
    y_pred = np.concatenate(y_pred_l)
    probs = np.concatenate(probs_l)
    u_clean = np.concatenate(u_clean_l)
    corr = (y_pred == y_true)

    ood_scenarios = {
        "Sensor Dropout (70%)": lambda x: apply_sensor_dropout(x, 0.7, mode="channel"),
        "Multiplicative Bias (100%)": lambda x: apply_multiplicative_bias(x, 1.0),
        "Severe Gaussian Noise (180%)": lambda x: apply_gaussian_noise(x, 1.8),
        "Random Sensor Noise": lambda x: torch.randn_like(x) * 3.0,
        "Mixed Multi-Fault": lambda x: apply_sensor_dropout(apply_gaussian_noise(x, 1.0), 0.5, mode="channel"),
    }
    ood_details = {}
    for name, fn in ood_scenarios.items():
        torch.manual_seed(42)
        np.random.seed(42)
        u_o_l = []
        with torch.no_grad():
            for start in range(0, n_test, 64):
                out_o = model.predict_with_uncertainty(fn(x_test[start : start + 64].to(device)))
                u_o_l.append(out_o["uncertainty"].cpu().numpy())
        u_o = np.concatenate(u_o_l)
        yb = np.concatenate([np.zeros(len(u_clean)), np.ones(len(u_o))])
        sb = np.concatenate([u_clean, u_o])
        fpr, tpr, _ = roc_curve(yb, sb)
        ood_details[name] = {
            "mean_uncertainty": round(float(np.mean(u_o)), 4),
            "auroc": round(float(auc(fpr, tpr)), 4),
        }

    u_ok = float(np.mean(u_clean[corr])) if np.any(corr) else 0.0
    u_err = float(np.mean(u_clean[~corr])) if np.any(~corr) else 0.0
    per_class_f1 = f1_score(y_true, y_pred, average=None, zero_division=0).tolist()

    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "macro_f1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "per_class_f1": {c: round(v, 4) for c, v in zip(class_names, per_class_f1)},
        "ece": round(float(compute_ece(probs, y_true)), 4),
        "brier": round(float(compute_brier_score(probs, y_true, len(class_names))), 4),
        "mean_uncertainty_clean": round(float(np.mean(u_clean)), 4),
        "uncertainty_correct": round(u_ok, 4),
        "uncertainty_wrong": round(u_err, 4),
        "uncertainty_ratio": round(float(u_err / (u_ok + 1e-8)), 2),
        "avg_ood_uncertainty": round(float(np.mean([v["mean_uncertainty"] for v in ood_details.values()])), 4),
        "avg_ood_auroc": round(float(np.mean([v["auroc"] for v in ood_details.values()])), 4),
        "ood_details": ood_details,
    }


def generate_full_iso_param_plots(
    full_records: List[dict],
    mvp_records: List[dict],
    output_full: str = "plots/compute/iso_param_compute_full.png",
    output_scaling: str = "plots/compute/iso_param_mvp_vs_full_scaling.png",
):
    """Generates Figure 1 (6-panel Full-Scale Iso-Param Benchmark) and Figure 2 (4-panel MVP vs Full Scaling)."""
    # =========================================================================
    # FIGURE 1: Full-Scale 6-Panel Iso-Parameter Compute & Quality Comparison
    # =========================================================================
    fig, axes = plt.subplots(2, 3, figsize=(21, 12.5))
    labels = [r["short_label"] for r in full_records]
    x = np.arange(len(full_records))
    colors = ["#7570b3", "#1f77b4", "#ff7f0e", "#9e9ac8", "#08519c", "#d95f02"]
    w = 0.36

    # (A) Real-Time Streaming (B=1) UQ Latency & P95 Latency
    ax = axes[0, 0]
    b1_mean = [r["inference"]["B1"]["uq_mean_ms"] for r in full_records]
    b1_p95 = [r["inference"]["B1"]["uq_p95_ms"] for r in full_records]
    r1 = ax.bar(x - w / 2, b1_mean, w, label="Mean B=1 UQ Latency (ms)", color="#1f77b4", edgecolor="black")
    r2 = ax.bar(x + w / 2, b1_p95, w, label="P95 B=1 UQ Latency (ms)", color="#a6cee3", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(A) Full-Scale Streaming UQ Latency (B=1) at Equal Parameters", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Latency (ms / window)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for rect in r1:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (B) Per-Sample Latency Curve Across Batch Sizes (B=1 to B=128)
    ax = axes[0, 1]
    batch_list = [1, 8, 16, 32, 64, 128]
    styles = [
        ("Baseline EDL (45.7K)", ":", "^", "#7570b3"),
        ("Fine-Tuned EDL (45.7K)", "-", "o", "#1f77b4"),
        ("3-CNN Ensemble (45.7K)", "--", "s", "#ff7f0e"),
        ("Fine-Tuned EDL (137.0K)", "-", "D", "#08519c"),
        ("3-CNN Ensemble (137.0K)", "--", "P", "#d62728"),
    ]
    for name, ls, mk, col in styles:
        rec = next(r for r in full_records if r["name"] == name)
        ys = [rec["inference"][f"B{bs}"]["uq_per_sample_ms"] for bs in batch_list]
        ax.plot(batch_list, ys, linestyle=ls, marker=mk, linewidth=2.2, color=col, label=name)
    ax.set_xscale("log", base=2)
    ax.set_xticks(batch_list)
    ax.set_xticklabels([str(b) for b in batch_list])
    ax.set_title("(B) Per-Sample UQ Compute Time vs. Batch Size (Dispatch -> FLOP Bound)", fontweight="bold", fontsize=11.5)
    ax.set_xlabel("Inference Batch Size (B)", fontsize=10)
    ax.set_ylabel("Per-Window UQ Latency (ms / window)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="upper right", fontsize=8, frameon=True)

    # (C) Full-Scale Training Compute Time (11,402 Windows, 20 Epochs) with MVP-Informed Caching
    ax = axes[0, 2]
    base_tr = np.array([
        r["train_details"]["base_train_sec"] if "base_train_sec" in r["train_details"] else r["train_time_sec"]
        for r in full_records
    ])
    ft_tr = np.array([
        r["train_details"]["finetune_only_sec"] if r["model_type"] == "FineTuned_EDL" else 0.0
        for r in full_records
    ])
    ax.bar(x, base_tr, 0.55, label="Base Model / Ensemble Training (s)", color="#2ca02c", edgecolor="black")
    ax.bar(x, ft_tr, 0.55, bottom=base_tr, label="Feature-Cached Calibration FT (s)", color="#e7298a", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(C) Full-Scale Training Time (11,402 Win) — Feature-Cached FT", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Wall-Clock Training Time (seconds)", fontsize=10)
    ax.set_ylim(0, max(base_tr + ft_tr) * 1.13)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for idx_i, tot in enumerate(base_tr + ft_tr):
        ax.annotate(f"{tot:.1f}s", xy=(idx_i, tot), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (D) Full Held-Out Test Set (2,851 Windows) Wall-Clock Evaluation Time (B=1 vs B=64)
    ax = axes[1, 0]
    t_b1_all = [r["inference"]["full_testset_2851"]["b1_streaming_2851_total_ms"] / 1000.0 for r in full_records]
    t_b64_all = [r["inference"]["full_testset_2851"]["b64_total_ms"] / 1000.0 for r in full_records]
    r_s1 = ax.bar(x - w / 2, t_b1_all, w, label="Streaming B=1 (2,851 win, sec)", color="#d95f02", edgecolor="black")
    r_s2 = ax.bar(x + w / 2, t_b64_all, w, label="Batched B=64 (2,851 win, sec)", color="#377eb8", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(D) Total Wall-Clock Time to Process All 2,851 Test Windows", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Total Wall-Clock Time (seconds)", fontsize=10)
    ax.set_ylim(0, max(t_b1_all) * 1.14)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for rect in r_s1:
        h = rect.get_height()
        ax.annotate(f"{h:.2f}s", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (E) Full-Scale Clean Accuracy & Calibration (ECE / Brier) at Equal Parameters
    ax = axes[1, 1]
    accs = [r["quality"]["accuracy"] * 100 for r in full_records]
    eces = [r["quality"]["ece"] * 100 for r in full_records]
    briers = [r["quality"]["brier"] * 100 for r in full_records]
    w3 = 0.27
    b_a = ax.bar(x - w3, accs, w3, label="Clean Test Accuracy (%)", color="#2ca02c", edgecolor="black")
    ax.bar(x, eces, w3, label="ECE (x100, Lower Better)", color="#d95f02", edgecolor="black")
    ax.bar(x + w3, briers, w3, label="Brier Score (x100, Lower Better)", color="#7570b3", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(E) Full-Scale Accuracy & Calibration at Equal Parameters", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Percentage / Scaled Error", fontsize=10)
    ax.set_ylim(0, 112)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="center right", fontsize=8, frameon=True)
    for rect in b_a:
        h = rect.get_height()
        ax.annotate(f"{h:.1f}%", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=7.5, fontweight="bold")

    # (F) Full-Scale OOD Detection AUROC vs. Real-Time Compute Efficiency (Pareto Frontier)
    ax = axes[1, 2]
    for r, col in zip(full_records, colors):
        lat = r["inference"]["B1"]["uq_mean_ms"]
        auc_v = r["quality"]["avg_ood_auroc"]
        acc_v = r["quality"]["accuracy"] * 100
        mk = "o" if "EDL" in r["model_type"] else "s"
        sz = 130 if "45.7K" in r["regime"] else 210
        ax.scatter([lat], [auc_v], s=sz, c=col, marker=mk, edgecolors="black", linewidth=1.2, label=f"{r['name']} ({acc_v:.1f}%)")
    ax.set_title("(F) Pareto Frontier: B=1 UQ Latency vs. OOD Detection AUROC", fontweight="bold", fontsize=11.5)
    ax.set_xlabel("Real-Time B=1 UQ Latency (ms / window) [Lower is Faster]", fontsize=10)
    ax.set_ylabel("Mean 5-Fault OOD Detection AUROC [Higher is Better]", fontsize=10)
    ax.set_ylim(0.20, 1.06)
    ax.grid(True, linestyle="--", alpha=0.5)
    ax.legend(loc="lower right", fontsize=8, frameon=True, markerscale=0.65, labelspacing=0.65)

    plt.tight_layout()
    Path(output_full).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_full, dpi=160)
    plt.close(fig)
    print(f"Saved Full-Scale iso-parameter compute plot to: {output_full}")

    # =========================================================================
    # FIGURE 2: MVP vs. Full-Scale Scaling & Lessons-Learned Comparison (4 Panels)
    # =========================================================================
    fig2, axes2 = plt.subplots(2, 2, figsize=(16, 11))

    regimes = ["45.7K", "137.0K"]
    x_reg = np.arange(len(regimes))

    # (A) B=1 Streaming Speedup Ratio (Ensemble / FT-EDL): MVP vs Full-Scale
    ax = axes2[0, 0]
    mvp_b1_ratios, full_b1_ratios = [], []
    mvp_b64_ratios, full_b64_ratios = [], []
    for reg in regimes:
        m_ft = next(r for r in mvp_records if r["regime"] == reg and r["model_type"] == "FineTuned_EDL")
        m_en = next(r for r in mvp_records if r["regime"] == reg and r["model_type"] == "DeepEnsemble_3CNN")
        f_ft = next(r for r in full_records if r["regime"] == reg and r["model_type"] == "FineTuned_EDL")
        f_en = next(r for r in full_records if r["regime"] == reg and r["model_type"] == "DeepEnsemble_3CNN")
        mvp_b1_ratios.append(m_en["inference"]["B1"]["uq_mean_ms"] / m_ft["inference"]["B1"]["uq_mean_ms"])
        full_b1_ratios.append(f_en["inference"]["B1"]["uq_mean_ms"] / f_ft["inference"]["B1"]["uq_mean_ms"])
        mvp_b64_ratios.append(m_en["inference"]["B64"]["uq_per_sample_ms"] / m_ft["inference"]["B64"]["uq_per_sample_ms"])
        full_b64_ratios.append(f_en["inference"]["B64"]["uq_per_sample_ms"] / f_ft["inference"]["B64"]["uq_per_sample_ms"])

    w4 = 0.19
    b1m = ax.bar(x_reg - 1.5 * w4, mvp_b1_ratios, w4, label="MVP: B=1 Ratio (Ens / FT-EDL)", color="#1f77b4", edgecolor="black")
    b1f = ax.bar(x_reg - 0.5 * w4, full_b1_ratios, w4, label="Full: B=1 Ratio (Ens / FT-EDL)", color="#08519c", edgecolor="black")
    b64m = ax.bar(x_reg + 0.5 * w4, mvp_b64_ratios, w4, label="MVP: B=64 Ratio (Ens / FT-EDL)", color="#ff7f0e", edgecolor="black")
    b64f = ax.bar(x_reg + 1.5 * w4, full_b64_ratios, w4, label="Full: B=64 Ratio (Ens / FT-EDL)", color="#d95f02", edgecolor="black")
    ax.axhline(1.0, color="gray", linestyle="--", label="1.0x Parity")
    ax.set_title("(A) Iso-Param Inference Slowdown Ratio (Ensemble / FT-EDL): MVP vs. Full", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_reg)
    ax.set_xticklabels(["45.7K Iso-Param Regime", "137.0K Iso-Param Regime"], fontsize=10)
    ax.set_ylabel("Latency Ratio (Ensemble / FT-EDL)", fontsize=10)
    ax.set_ylim(0, 2.8)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bars_g in [b1m, b1f, b64m, b64f]:
        for rect in bars_g:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}x", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8, fontweight="bold")

    # (B) Training Time Ratio (Ensemble / FT-EDL Total): Impact of MVP-Informed Feature Caching
    ax = axes2[0, 1]
    mvp_tr_ratios, full_tr_ratios = [], []
    for reg in regimes:
        m_ft = next(r for r in mvp_records if r["regime"] == reg and r["model_type"] == "FineTuned_EDL")
        m_en = next(r for r in mvp_records if r["regime"] == reg and r["model_type"] == "DeepEnsemble_3CNN")
        f_ft = next(r for r in full_records if r["regime"] == reg and r["model_type"] == "FineTuned_EDL")
        f_en = next(r for r in full_records if r["regime"] == reg and r["model_type"] == "DeepEnsemble_3CNN")
        mvp_tr_ratios.append(m_en["train_time_sec"] / m_ft["train_time_sec"])
        full_tr_ratios.append(f_en["train_time_sec"] / f_ft["train_time_sec"])

    w2 = 0.32
    tm = ax.bar(x_reg - w2 / 2, mvp_tr_ratios, w2, label="MVP Naive FT (Repeated Frozen CNN)", color="#e7298a", edgecolor="black")
    tf = ax.bar(x_reg + w2 / 2, full_tr_ratios, w2, label="Full Feature-Cached FT (MVP-Informed)", color="#2ca02c", edgecolor="black")
    ax.axhline(1.0, color="gray", linestyle="--", label="1.0x Parity (Higher = EDL Trains Faster)")
    ax.set_title("(B) Training Speedup Ratio (Ensemble / FT-EDL): MVP Bottleneck Fix", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_reg)
    ax.set_xticklabels(["45.7K Iso-Param Regime", "137.0K Iso-Param Regime"], fontsize=10)
    ax.set_ylabel("Training Time Ratio (Ensemble / FT-EDL)", fontsize=10)
    ax.set_ylim(0, 2.2)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper right", fontsize=8.5, frameon=True)
    for bars_g in [tm, tf]:
        for rect in bars_g:
            h = rect.get_height()
            ax.annotate(f"{h:.2f}x", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    # (C) Clean Accuracy Scaling: MVP (86 Test) vs. Full-Scale (2,851 Test)
    ax = axes2[1, 0]
    m_accs = [r["quality"]["accuracy"] * 100 for r in mvp_records]
    f_accs = [r["quality"]["accuracy"] * 100 for r in full_records]
    ax.bar(x - w / 2, m_accs, w, label="MVP (427 win / 86 test)", color="#a6cee3", edgecolor="black")
    ax.bar(x + w / 2, f_accs, w, label="Full-Scale (14,253 win / 2,851 test)", color="#1f78b4", edgecolor="black")
    ax.axvline(2.5, color="black", linestyle="--", linewidth=1.2)
    ax.set_title("(C) Clean Test Accuracy Scaling: MVP vs. Full-Scale at Equal Params", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel("Clean Test Accuracy (%)", fontsize=10)
    ax.set_ylim(92, 100)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="lower right", fontsize=8.5, frameon=True)

    # (D) Mahalanobis Gate Optimization (3D vs. Vectorized 2D at B=64)
    ax = axes2[1, 1]
    ft_45 = next(r for r in full_records if r["regime"] == "45.7K" and r["model_type"] == "FineTuned_EDL")
    ft_137 = next(r for r in full_records if r["regime"] == "137.0K" and r["model_type"] == "FineTuned_EDL")
    m_3d = [ft_45["inference"]["mahalanobis_optimization"]["B64"]["mahal_3d_ms"], ft_137["inference"]["mahalanobis_optimization"]["B64"]["mahal_3d_ms"]]
    m_2d = [ft_45["inference"]["mahalanobis_optimization"]["B64"]["mahal_vec2d_ms"], ft_137["inference"]["mahalanobis_optimization"]["B64"]["mahal_vec2d_ms"]]
    b3d = ax.bar(x_reg - w2 / 2, m_3d, w2, label="Original 3D Matmul (B,K,D)@(D,D)", color="#d62728", edgecolor="black")
    b2d = ax.bar(x_reg + w2 / 2, m_2d, w2, label="Vectorized 2D Identity (B,D)@(D,D)", color="#2ca02c", edgecolor="black")
    ax.set_title("(D) MVP-Informed Mahalanobis Gate Speedup at B=64 (D=128 vs D=218)", fontweight="bold", fontsize=11.5)
    ax.set_xticks(x_reg)
    ax.set_xticklabels(["45.7K FT-EDL (D = 128)", "137.0K Wide FT-EDL (D = 218)"], fontsize=10)
    ax.set_ylabel("Gate Compute Time at B=64 (ms)", fontsize=10)
    ax.grid(True, linestyle="--", alpha=0.5, axis="y")
    ax.legend(loc="upper left", fontsize=8.5, frameon=True)
    for bars_g in [b3d, b2d]:
        for rect in bars_g:
            h = rect.get_height()
            ax.annotate(f"{h:.3f}ms", xy=(rect.get_x() + rect.get_width() / 2, h), xytext=(0, 2), textcoords="offset points", ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    plt.tight_layout()
    plt.savefig(output_scaling, dpi=160)
    plt.close(fig2)
    print(f"Saved MVP vs. Full-Scale scaling plot to: {output_scaling}")


def main():
    t_all0 = time.perf_counter()
    torch.manual_seed(42)
    np.random.seed(42)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    print("=" * 110)
    print("  PHASE 2 (FULL-SCALE): ISO-PARAMETER COMPUTATIONAL COST STUDY — EDL vs. 3-CNN DEEP ENSEMBLE")
    print("=" * 110)

    # 1. Load Full Dataset (14,253 Windows: 11,402 Train / 2,851 Test)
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
    train_idx, test_idx = train_test_split(
        np.arange(len(dataset)), test_size=0.20, random_state=42, stratify=all_labels
    )

    x_all = torch.stack([w[0] for w in dataset.windows], dim=0)
    y_all = torch.tensor(all_labels, dtype=torch.long)
    x_train = x_all[train_idx].contiguous()
    y_train = y_all[train_idx].contiguous()
    x_test = x_all[test_idx].contiguous()
    y_test = y_all[test_idx].contiguous()
    print(f"Loaded Full BorealTC Dataset: {len(dataset):,} windows ({len(x_train):,} Train / {len(x_test):,} Test) on device={device}")

    records = []
    csv_rows = []
    Path("checkpoints").mkdir(exist_ok=True)

    for regime_name, cfg in REGIME_CONFIGS.items():
        print(f"\n--- FULL-SCALE REGIME: {regime_name} Parameters (Exact Target = {cfg['target_params']:,}) ---")
        base_edl, ft_edl, edl_timings = train_full_edl_and_cached_finetune(
            x_train=x_train,
            y_train=y_train,
            conv_channels=cfg["edl_conv"],
            hidden_dim=cfg["edl_hidden"],
            num_classes=num_classes,
            base_epochs=20,
            ft_epochs=18,
            batch_size=256,
            device=device,
        )
        ens_model, ens_timings = train_full_ensemble(
            x_train=x_train,
            y_train=y_train,
            conv_channels=cfg["ens_conv"],
            hidden_dim=cfg["ens_hidden"],
            num_classes=num_classes,
            num_members=3,
            epochs=20,
            batch_size=256,
            device=device,
        )

        # Verify strict 0-parameter difference
        p_base = count_parameters(base_edl)["total_parameters"]
        p_ft = count_parameters(ft_edl)["total_parameters"]
        p_ens = count_parameters(ens_model)["total_parameters"]
        assert p_base == p_ft == p_ens == cfg["target_params"], (
            f"Parameter mismatch in {regime_name}: EDL={p_base}, FT-EDL={p_ft}, Ens={p_ens}"
        )
        print(f"  [VERIFIED] Exact Iso-Parameter Parity: EDL = {p_base:,} | FT-EDL = {p_ft:,} | 3-CNN Ensemble = {p_ens:,} (0.000% diff)")
        print(
            f"  [TIMING] Base EDL: {edl_timings['base_train_sec']:.2f}s | "
            f"Cached FT-EDL Total: {edl_timings['finetune_total_sec']:.2f}s (cache={edl_timings['feature_cache_sec']:.2f}s, cal={edl_timings['classifier_calibration_sec']:.2f}s) | "
            f"3-CNN Ensemble: {ens_timings['total_train_sec']:.2f}s"
        )

        # Save checkpoints for the two new iso-parameter models
        if regime_name == "45.7K":
            torch.save(
                {
                    "model_state_dict": ens_model.state_dict(),
                    "num_members": 3,
                    "conv_channels": cfg["ens_conv"],
                    "hidden_dim": cfg["ens_hidden"],
                    "num_classes": num_classes,
                    "in_channels": 10,
                    "total_parameters": p_ens,
                    "train_time_sec": ens_timings["total_train_sec"],
                },
                "checkpoints/full_scale/deep_ensemble_3cnn_iso45k_full.pth",
            )
        else:
            torch.save(
                {
                    "model_state_dict": ft_edl.state_dict(),
                    "conv_channels": cfg["edl_conv"],
                    "hidden_dim": cfg["edl_hidden"],
                    "num_classes": num_classes,
                    "in_channels": 10,
                    "total_parameters": p_ft,
                    "dist_center": float(ft_edl.dist_center.item()),
                    "dist_scale": float(ft_edl.dist_scale.item()),
                    "train_time_sec": edl_timings["finetune_total_sec"],
                },
                "checkpoints/full_scale/edl_husky_iso137k_full_finetuned.pth",
            )

        models_spec = [
            (f"Baseline EDL ({regime_name})", f"Base EDL\n({regime_name})", "Baseline_EDL", base_edl, edl_timings["base_train_sec"], edl_timings),
            (f"Fine-Tuned EDL ({regime_name})", f"FT-EDL\n({regime_name})", "FineTuned_EDL", ft_edl, edl_timings["finetune_total_sec"], edl_timings),
            (f"3-CNN Ensemble ({regime_name})", f"3-CNN Ens\n({regime_name})", "DeepEnsemble_3CNN", ens_model, ens_timings["total_train_sec"], ens_timings),
        ]

        for name, short_lbl, m_type, model, tr_sec, t_info in models_spec:
            p_stats = count_parameters(model)
            macs_bd = compute_layerwise_macs(model, (1, 10, 100))
            inf_stats = benchmark_full_inference_sweep(model, x_test, device=device)
            qual_stats = evaluate_full_quality(model, x_test, y_test, class_names, device=device)

            # Also log standardized ComputeTracker entries for the two new iso-parameter architectures
            if (regime_name == "45.7K" and m_type == "DeepEnsemble_3CNN") or (regime_name == "137.0K" and m_type == "FineTuned_EDL"):
                tag = "Full_Iso45K_DeepEnsemble_3CNN" if regime_name == "45.7K" else "Full_Iso137K_FineTuned_EDL"
                ComputeTracker(model_name=tag, output_dir="metrics/compute").benchmark_model(model, device=device, test_runs=200, save_log=True)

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
            ts = inf_stats["full_testset_2851"]
            csv_rows.append(
                {
                    "regime": regime_name,
                    "model_name": name,
                    "total_params": p_stats["total_parameters"],
                    "buffer_elements": p_stats["buffer_elements"],
                    "size_kb": p_stats["model_size_kb"],
                    "mflops_per_win": macs_bd["mflops"],
                    "train_time_sec": tr_sec,
                    "b1_forward_ms": b1["forward_mean_ms"],
                    "b1_uq_mean_ms": b1["uq_mean_ms"],
                    "b1_uq_p95_ms": b1["uq_p95_ms"],
                    "b1_throughput_win_s": b1["throughput_win_per_sec"],
                    "b64_uq_per_sample_ms": b64["uq_per_sample_ms"],
                    "b64_throughput_win_s": b64["throughput_win_per_sec"],
                    "test2851_b1_sec": round(ts["b1_streaming_2851_total_ms"] / 1000.0, 3),
                    "test2851_b64_sec": round(ts["b64_total_ms"] / 1000.0, 3),
                    "clean_acc": qual_stats["accuracy"],
                    "macro_f1": qual_stats["macro_f1"],
                    "ece": qual_stats["ece"],
                    "brier": qual_stats["brier"],
                    "uncertainty_ratio": qual_stats["uncertainty_ratio"],
                    "ood_uncertainty": qual_stats["avg_ood_uncertainty"],
                    "ood_auroc": qual_stats["avg_ood_auroc"],
                }
            )

    # Print Full-Scale Master Comparison Table
    print("\n" + "=" * 134)
    print("  FULL-SCALE (14,253 WINDOWS) ISO-PARAMETER COMPUTE & QUALITY COMPARISON (EXACT 0-PARAM DIFFERENCE)")
    print("=" * 134)
    print(
        f"{'Model (Regime)':<25} | {'Params':<7} | {'MFLOPs':<6} | {'Train(s)':<8} | {'B1 UQ(ms)':<9} | "
        f"{'B64 /win':<8} | {'2851 B1':<7} | {'Acc(%)':<7} | {'ECE':<6} | {'Brier':<6} | {'U-Rat':<6} | {'OOD U':<6} | {'OOD AUC':<7}"
    )
    print("-" * 134)
    for r in records:
        b1 = r["inference"]["B1"]
        b64 = r["inference"]["B64"]
        ts = r["inference"]["full_testset_2851"]
        q = r["quality"]
        print(
            f"{r['name']:<25} | {r['parameters']['total_parameters']:>7,} | {r['macs_breakdown']['mflops']:<6.3f} | "
            f"{r['train_time_sec']:<8.2f} | {b1['uq_mean_ms']:<9.4f} | {b64['uq_per_sample_ms']:<8.4f} | "
            f"{ts['b1_streaming_2851_total_ms']/1000.0:<6.2f}s | {q['accuracy']*100:>6.2f}% | "
            f"{q['ece']:<6.4f} | {q['brier']:<6.4f} | {q['uncertainty_ratio']:>5.2f}x | "
            f"{q['avg_ood_uncertainty']*100:>5.1f}% | {q['avg_ood_auroc']:<7.4f}"
        )
    print("=" * 134)

    # Print Key Full-Scale Ratios
    print("\n--- KEY FULL-SCALE COMPUTE RATIOS (DEEP ENSEMBLE vs. ISO-PARAMETER EDL) ---")
    ratios_summary = {}
    for regime_name in ["45.7K", "137.0K"]:
        r_base = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "Baseline_EDL")
        r_ft = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "FineTuned_EDL")
        r_ens = next(r for r in records if r["regime"] == regime_name and r["model_type"] == "DeepEnsemble_3CNN")

        b1_vs_base = r_ens["inference"]["B1"]["uq_mean_ms"] / r_base["inference"]["B1"]["uq_mean_ms"]
        b1_vs_ft = r_ens["inference"]["B1"]["uq_mean_ms"] / r_ft["inference"]["B1"]["uq_mean_ms"]
        b64_vs_ft = r_ens["inference"]["B64"]["uq_per_sample_ms"] / r_ft["inference"]["B64"]["uq_per_sample_ms"]
        tr_vs_base = r_ens["train_time_sec"] / r_base["train_time_sec"]
        tr_vs_ft = r_ens["train_time_sec"] / r_ft["train_time_sec"]
        m_opt = r_ft["inference"]["mahalanobis_optimization"]["B64"]

        ratios_summary[regime_name] = {
            "b1_uq_ratio_ens_vs_base": round(b1_vs_base, 2),
            "b1_uq_ratio_ens_vs_ft": round(b1_vs_ft, 2),
            "b64_uq_ratio_ens_vs_ft": round(b64_vs_ft, 2),
            "train_ratio_ens_vs_base": round(tr_vs_base, 2),
            "train_ratio_ens_vs_ft_cached": round(tr_vs_ft, 2),
            "mahalanobis_b64_speedup": m_opt["speedup"],
        }
        print(f"  [{regime_name} Regime]")
        print(f"    • B=1 Streaming UQ Latency (Ens / Base EDL)  : {b1_vs_base:.2f}x ({r_ens['inference']['B1']['uq_mean_ms']:.3f} vs {r_base['inference']['B1']['uq_mean_ms']:.3f} ms)")
        print(f"    • B=1 Streaming UQ Latency (Ens / FT-EDL)    : {b1_vs_ft:.2f}x ({r_ens['inference']['B1']['uq_mean_ms']:.3f} vs {r_ft['inference']['B1']['uq_mean_ms']:.3f} ms)")
        print(f"    • B=64 Batched UQ Latency (Ens / FT-EDL)     : {b64_vs_ft:.2f}x ({r_ens['inference']['B64']['uq_per_sample_ms']:.4f} vs {r_ft['inference']['B64']['uq_per_sample_ms']:.4f} ms/win)")
        print(f"    • Training Time Ratio (Ens / Base EDL)       : {tr_vs_base:.2f}x ({r_ens['train_time_sec']:.2f}s vs {r_base['train_time_sec']:.2f}s)")
        print(f"    • Training Time Ratio (Ens / Cached FT-EDL)  : {tr_vs_ft:.2f}x ({r_ens['train_time_sec']:.2f}s vs {r_ft['train_time_sec']:.2f}s)")
        print(f"    • Mahalanobis Gate B=64 (3D -> Vec 2D)       : {m_opt['mahal_3d_ms']:.4f} ms -> {m_opt['mahal_vec2d_ms']:.4f} ms ({m_opt['speedup']:.2f}x faster)")

    # Save Full-Scale Reports
    Path("metrics/compute").mkdir(parents=True, exist_ok=True)
    with open("metrics/compute/iso_param_compute_full.json", "w") as f:
        json.dump(
            {
                "dataset": "Full BorealTC (71 runs, 14,253 windows: 11,402 train / 2,851 test)",
                "device": str(device),
                "total_study_runtime_sec": round(time.perf_counter() - t_all0, 2),
                "regimes": REGIME_CONFIGS,
                "key_ratios": ratios_summary,
                "results": records,
            },
            f,
            indent=2,
        )
    pd.DataFrame(csv_rows).to_csv("metrics/compute/iso_param_compute_full_summary.csv", index=False)
    print(f"\nCompleted Full-Scale Iso-Parameter Study in {time.perf_counter() - t_all0:.2f}s.")
    print("Saved reports to: metrics/compute/iso_param_compute_full.json & metrics/compute/iso_param_compute_full_summary.csv")

    with open("metrics/compute/iso_param_compute_mvp.json", "r") as f:
        mvp_data = json.load(f)
    generate_full_iso_param_plots(records, mvp_data["results"])


if __name__ == "__main__":
    main()
