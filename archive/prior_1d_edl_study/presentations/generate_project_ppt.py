#!/usr/bin/env python3
"""
Generates a 10-slide blank PowerPoint presentation (BorealTC_Husky_EDL_Presentation.pptx)
with no decorative templates (pure blank white slides, black text, data tables, and plots),
covering the BorealTC Husky A200 Evidential Deep Learning project and all experimental results.
"""

from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN


BLACK = RGBColor(0, 0, 0)
DARK_GRAY = RGBColor(50, 50, 50)


def add_blank_slide(prs: Presentation):
    """Adds a completely blank slide (layout 6) with no template styling."""
    blank_layout = prs.slide_layouts[6]
    return prs.slides.add_slide(blank_layout)


def add_title(slide, text: str, subtitle: str = ""):
    """Adds a plain black title (and optional subtitle) at the top of a blank slide."""
    tx_box = slide.shapes.add_textbox(Inches(0.5), Inches(0.3), Inches(12.3), Inches(0.9))
    tf = tx_box.text_frame
    tf.word_wrap = True

    p = tf.paragraphs[0]
    p.text = text
    p.font.size = Pt(22)
    p.font.bold = True
    p.font.color.rgb = BLACK
    p.font.name = "Arial"

    if subtitle:
        p2 = tf.add_paragraph()
        p2.text = subtitle
        p2.font.size = Pt(12)
        p2.font.bold = False
        p2.font.color.rgb = DARK_GRAY
        p2.font.name = "Arial"


def add_bullet_box(
    slide,
    items,
    left: float = 0.5,
    top: float = 1.25,
    width: float = 12.3,
    height: float = 5.8,
    font_size: int = 12,
):
    """Adds a plain text box with bullet points (supports (heading, subbullets) or plain strings)."""
    tx_box = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tx_box.text_frame
    tf.word_wrap = True

    first = True
    for item in items:
        if isinstance(item, tuple):
            heading, subs = item
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = f"• {heading}"
            p.font.size = Pt(font_size)
            p.font.bold = True
            p.font.color.rgb = BLACK
            p.font.name = "Arial"
            p.space_after = Pt(3)
            for s in subs:
                ps = tf.add_paragraph()
                ps.text = f"    - {s}"
                ps.font.size = Pt(font_size - 1)
                ps.font.bold = False
                ps.font.color.rgb = BLACK
                ps.font.name = "Arial"
                ps.space_after = Pt(2)
        else:
            p = tf.paragraphs[0] if first else tf.add_paragraph()
            first = False
            p.text = f"• {item}"
            p.font.size = Pt(font_size)
            p.font.bold = False
            p.font.color.rgb = BLACK
            p.font.name = "Arial"
            p.space_after = Pt(5)


def add_plain_table(
    slide,
    headers,
    rows,
    left: float,
    top: float,
    width: float,
    height: float,
    font_size: int = 9,
):
    """Adds a plain table with simple black text and no decorative theme colors."""
    n_rows = len(rows) + 1
    n_cols = len(headers)
    shape = slide.shapes.add_table(n_rows, n_cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table

    for c_idx, h_text in enumerate(headers):
        cell = table.cell(0, c_idx)
        cell.text = str(h_text)
        for p in cell.text_frame.paragraphs:
            p.font.size = Pt(font_size)
            p.font.bold = True
            p.font.color.rgb = BLACK
            p.font.name = "Arial"

    for r_idx, row_data in enumerate(rows):
        for c_idx, val in enumerate(row_data):
            cell = table.cell(r_idx + 1, c_idx)
            cell.text = str(val)
            for p in cell.text_frame.paragraphs:
                p.font.size = Pt(font_size)
                p.font.bold = (c_idx == 0)
                p.font.color.rgb = BLACK
                p.font.name = "Arial"

    return shape


REPO_ROOT = Path(__file__).resolve().parents[1]


def build_presentation(output_path: str = None):
    if output_path is None:
        output_path = str(REPO_ROOT / "presentations" / "BorealTC_Husky_EDL_Presentation.pptx")
    prs = Presentation()
    # Set standard 16:9 widescreen dimensions (13.333 x 7.5 inches)
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    # =========================================================================
    # SLIDE 1: Title & Project Overview
    # =========================================================================
    s1 = add_blank_slide(prs)
    add_title(
        s1,
        "Slide 1: Clearpath Husky A200 Terrain Classification & Uncertainty Quantification",
        "Evidential Deep Learning (EDL), Optuna Calibration HPO, Deep Ensemble Benchmark & Full Sensor Ablation (BorealTC Dataset)",
    )
    add_bullet_box(
        s1,
        [
            (
                "Project Objective",
                [
                    "Build a real-time, uncertainty-aware terrain classification pipeline for the Clearpath Husky A200 UGV operating in boreal environments.",
                    "Quantify epistemic uncertainty in a single forward pass using Evidential Deep Learning (EDL) to detect Out-of-Distribution (OOD) sensor faults (>90% uncertainty goal).",
                ],
            ),
            (
                "End-to-End Contributions Completed",
                [
                    "1. Multi-Sensor Data Ingestion: Synchronized 100 Hz IMU (6ch) and ~6.5 Hz wheel proprioception (4ch) across 71 field runs (14,253 sliding windows).",
                    "2. Model Architecture & Scaling: Scaled 1D-CNN Evidential Classifier and 3-CNN Deep Ensemble from 427-window MVP to full 14,253-window dataset (33.4x scale-up).",
                    "3. Optuna Hyperparameter Optimization (HPO): Reduced ECE by 80.3% (0.2798 -> 0.0551) and Brier score by 68.3% (0.2276 -> 0.0721), boosted Error Uncertainty Ratio 3.39x (2.25x -> 7.63x), and improved OOD AUROC to 0.9684.",
                    "4. Full Sensor Ablation Study: Trained and profiled 31 models across 11 sensor modality combinations and all 10 individual channels (standalone 1-ch, Leave-One-Channel-Out 9-ch, and zero-shot runtime failure).",
                    "5. Standardized Compute Profiling: Tracked parameters (45,669), MFLOPs (2.624), inference latency (0.565 ms), and Real-Time Factor (0.000565 = 1,769x real-time).",
                ],
            ),
        ],
        top=1.35,
        font_size=13,
    )

    # =========================================================================
    # SLIDE 2: Dataset & Multi-Sensor Ingestion Pipeline
    # =========================================================================
    s2 = add_blank_slide(prs)
    add_title(
        s2,
        "Slide 2: BorealTC Husky A200 Dataset & 100 Hz Sensor Fusion Pipeline",
        "71 Field Runs | 14,253 Sliding Windows (1.0s Window, 0.5s Stride) | 10 Synchronized Sensor Channels | 5 Terrain Classes",
    )
    add_bullet_box(
        s2,
        [
            (
                "Asynchronous Multi-Sensor Alignment (align_imu_and_pro)",
                [
                    "IMU Stream (100 Hz, 6 channels): Angular velocity wx, wy, wz (rad/s) and linear acceleration ax, ay, az (m/s^2).",
                    "Proprioception Stream (~6.5 Hz, 4 channels): Motor currents curL, curR (A) and wheel velocities velL, velR (m/s).",
                    "Resampled onto a common 10 ms (100 Hz) time grid with causal forward/backward filling -> window tensor shape (C=10, T=100).",
                ],
            ),
            (
                "Dataset Partition & Class Census (14,253 Total Windows)",
                [
                    "Stratified 80/20 Split: 11,402 Training windows | 2,851 Held-Out Test windows.",
                    "ASPHALT: 7 runs (1,135 windows) | FLOORING: 10 runs (4,281 windows) | ICE: 13 runs (4,587 windows).",
                    "SANDY_LOAM: 14 runs (1,321 windows) | SNOW: 27 runs (2,929 windows).",
                ],
            ),
        ],
        left=0.5,
        top=1.25,
        width=6.0,
        height=5.8,
        font_size=11,
    )
    p_s2 = REPO_ROOT / "plots/mvp/husky_sensor_data_visualization.png"
    if p_s2.exists():
        s2.shapes.add_picture(str(p_s2), Inches(6.6), Inches(1.25), width=Inches(6.2))

    # =========================================================================
    # SLIDE 3: Model Architecture & Evidential Uncertainty Formulation
    # =========================================================================
    s3 = add_blank_slide(prs)
    add_title(
        s3,
        "Slide 3: Evidential 1D-CNN Architecture & Mahalanobis Density Support Gate",
        "Single-Pass Dirichlet Uncertainty Quantification vs. 3-CNN Deep Ensemble Baseline",
    )
    add_bullet_box(
        s3,
        [
            (
                "1D-CNN Feature Backbone (EvidentialClassifier1D — 45,669 Parameters)",
                [
                    "Block 1: Conv1d(in_channels -> 32, k=5, p=2) + BatchNorm1d(32) + ReLU + MaxPool1d(2) -> shape (B, 32, 50).",
                    "Block 2: Conv1d(32 -> 64, k=5, p=2) + BatchNorm1d(64) + ReLU + MaxPool1d(2) -> shape (B, 64, 25).",
                    "Block 3: Conv1d(64 -> 128, k=3, p=1) + BatchNorm1d(128) + ReLU + AdaptiveAvgPool1d(1) -> latent vector z in R^128.",
                    "Classifier Head: Linear(128 -> 64) + ReLU + Dropout(0.3) + Linear(64 -> 5) + Softplus -> raw evidence e_raw >= 0.",
                ],
            ),
            (
                "OOD-Contrastive Mahalanobis Density Gate & Dirichlet Evidential Formulation",
                [
                    "Squared Mahalanobis Distance: d^2(z) = min_{c in 1..5} (z - mu_c)^T M (z - mu_c), where M = Sigma_ID^{-1/2} P^gamma Sigma_ID^{-1/2}.",
                    "Density Support Gate: Phi(z) = sigmoid(-dist_scale * (d^2(z) - dist_center)) in (0, 1); Gated Evidence: e = e_raw * Phi(z).",
                    "Dirichlet Concentration: alpha_k = e_k + 1; Dirichlet Strength: S = sum_{k=1}^5 alpha_k; Predictive Probs: p_k = alpha_k / S.",
                    "Epistemic Uncertainty (Vacuity): u = K / S = 5 / S in (0, 1]. Clean ID samples -> high S (low u); OOD faults -> S -> 5 (u -> 1.0).",
                ],
            ),
            (
                "3-CNN Deep Ensemble Baseline (DeepEnsembleCNN — 137,007 Parameters)",
                [
                    "M = 3 independently seeded SoftmaxClassifier1D models (seeds 101, 202, 303) with temperature scaling (T = 1.25).",
                    "Uncertainty decomposed into Normalized Total Shannon Entropy H(p_bar)/ln(5), Aleatoric Entropy, and Epistemic BALD Mutual Information.",
                ],
            ),
        ],
        top=1.25,
        font_size=11,
    )

    # =========================================================================
    # SLIDE 4: Scaling from MVP (427 Windows) to Full Dataset (14,253 Windows)
    # =========================================================================
    s4 = add_blank_slide(prs)
    add_title(
        s4,
        "Slide 4: Dataset Scaling — 10-Run MVP (427 Windows) vs. Full Dataset (14,253 Windows)",
        "33.4x Increase in Dataset Size (86 Held-Out MVP Test Windows -> 2,851 Held-Out Full Test Windows)",
    )
    mvp_vs_full_headers = [
        "Metric / Benchmark Criterion",
        "MVP Baseline EDL (86 Test)",
        "MVP Fine-Tuned EDL (86 Test)",
        "Full Baseline EDL (2,851 Test)",
        "Full Fine-Tuned EDL (Post-HPO)",
        "Full 3-CNN Ensemble (2,851 Test)",
    ]
    mvp_vs_full_rows = [
        ["Total Dataset Windows (Train / Test)", "427 (341 / 86)", "427 (341 / 86)", "14,253 (11,402 / 2,851)", "14,253 (11,402 / 2,851)", "14,253 (11,402 / 2,851)"],
        ["Field Runs Included", "10 runs (2/terrain)", "10 runs (2/terrain)", "71 runs (All runs)", "71 runs (All runs)", "71 runs (All runs)"],
        ["Clean Test Accuracy (%)", "95.35%", "95.35%", "96.56%", "96.32%", "98.21%"],
        ["Clean Macro F1-Score", "0.9469", "0.9469", "0.9461", "0.9425", "0.9716"],
        ["Expected Calibration Error (ECE)", "0.0970", "0.2687", "0.0930", "0.0551 (Best)", "0.0879"],
        ["Multi-Class Brier Score", "0.0890", "0.2140", "0.0644", "0.0721", "0.0415"],
        ["Error Uncertainty Ratio (Wrong/Corr)", "3.12x", "2.18x", "4.90x", "7.63x (Best)", "2.45x"],
        ["Average OOD Uncertainty (5 Faults)", "28.90%", "96.17%", "17.83%", "90.97% (>90% Goal)", "31.20%"],
        ["Average OOD Detection AUROC", "0.4910", "0.9701", "0.3619", "0.9684 (Best)", "0.5424"],
        ["Model Parameters / MFLOPs", "45,669 / 2.590", "45,669 / 2.624", "45,669 / 2.590", "45,669 / 2.624", "137,007 / 7.769"],
    ]
    add_plain_table(s4, mvp_vs_full_headers, mvp_vs_full_rows, left=0.5, top=1.3, width=12.3, height=5.5, font_size=10)

    # =========================================================================
    # SLIDE 5: Optuna Hyperparameter Optimization for Uncertainty Calibration
    # =========================================================================
    s5 = add_blank_slide(prs)
    add_title(
        s5,
        "Slide 5: Optuna Hyperparameter Optimization (HPO) on Full-Scale Fine-Tuned EDL",
        "60-Trial TPE Study Optimizing ECE, Brier Score, Error Uncertainty Ratio, Clean Accuracy, and OOD Detection AUROC",
    )
    hpo_headers = ["Metric (2,851 Test Windows)", "Pre-HPO EDL", "Post-HPO EDL", "Improvement / Status"]
    hpo_rows = [
        ["Clean Test Accuracy", "96.18%", "96.32%", "+0.14% (Improved)"],
        ["Clean Macro F1-Score", "0.9387", "0.9425", "+0.0038 (Improved)"],
        ["Expected Calibration Error (ECE)", "0.2798", "0.0551", "-80.3% (5.1x Better)"],
        ["Multi-Class Brier Score", "0.2276", "0.0721", "-68.3% (3.2x Better)"],
        ["Clean Uncertainty (Correct)", "0.3790", "0.0914", "-0.2876 (Well-Calibrated)"],
        ["Clean Uncertainty (Wrong)", "0.8526", "0.6980", "High Error Sensitivity"],
        ["Error Uncertainty Ratio", "2.25x", "7.63x", "+5.39x (3.39x Gain)"],
        ["Mean OOD Uncertainty", "96.24%", "90.97%", "PASSED (>90% Target)"],
        ["Mean OOD Detection AUROC", "0.9572", "0.9684", "+0.0112 (Improved)"],
        ["Severe Noise (180%) AUROC", "0.8651", "0.9306", "+0.0655 (+6.6% Gain)"],
    ]
    add_plain_table(s5, hpo_headers, hpo_rows, left=0.4, top=1.25, width=5.6, height=5.6, font_size=9)
    p_s5 = REPO_ROOT / "plots/full_scale/edl_hpo_calibration_optimization.png"
    if p_s5.exists():
        s5.shapes.add_picture(str(p_s5), Inches(6.15), Inches(1.25), width=Inches(6.75))

    # =========================================================================
    # SLIDE 6: Full-Scale Head-to-Head Benchmark: EDL vs. 3-CNN Deep Ensemble
    # =========================================================================
    s6 = add_blank_slide(prs)
    add_title(
        s6,
        "Slide 6: Head-to-Head Benchmark — Post-HPO EDL vs. 3-CNN Deep Ensemble",
        "Per-Terrain F1-Scores and Out-of-Distribution (OOD) Fault Detection on 2,851 Held-Out Test Windows",
    )
    bench_headers = ["Terrain / OOD Scenario", "Baseline EDL", "Post-HPO EDL", "3-CNN Ensemble"]
    bench_rows = [
        ["Terrain F1: ASPHALT", "85.47%", "83.75%", "92.17%"],
        ["Terrain F1: FLOORING", "98.43%", "98.71%", "99.42%"],
        ["Terrain F1: ICE", "98.69%", "98.58%", "99.34%"],
        ["Terrain F1: SANDY_LOAM", "94.72%", "95.51%", "97.58%"],
        ["Terrain F1: SNOW", "95.75%", "94.68%", "97.26%"],
        ["OOD: Sensor Dropout (70%)", "U:20.2% (AUC 0.37)", "U:93.5% (AUC 0.970)", "U:45.4% (AUC 0.856)"],
        ["OOD: Mult. Bias (100%)", "U: 5.2% (AUC 0.14)", "U:100% (AUC 0.994)", "U: 8.2% (AUC 0.123)"],
        ["OOD: Gaussian Noise (180%)", "U:32.1% (AUC 0.75)", "U:74.4% (AUC 0.931)", "U:47.1% (AUC 0.772)"],
        ["OOD: Random Sensor Noise", "U: 3.5% (AUC 0.04)", "U:100% (AUC 0.994)", "U: 8.5% (AUC 0.128)"],
        ["OOD: Mixed Multi-Fault", "U:28.2% (AUC 0.50)", "U:86.9% (AUC 0.954)", "U:47.0% (AUC 0.834)"],
    ]
    add_plain_table(s6, bench_headers, bench_rows, left=0.4, top=1.25, width=5.6, height=5.6, font_size=9)
    p_s6 = REPO_ROOT / "plots/full_scale/full_dataset_edl_vs_ensemble_benchmark.png"
    if p_s6.exists():
        s6.shapes.add_picture(str(p_s6), Inches(6.15), Inches(1.25), width=Inches(6.75))

    # =========================================================================
    # SLIDE 7: Progressive Fault Robustness Sweeps (0% to 100% Severity)
    # =========================================================================
    s7 = add_blank_slide(prs)
    add_title(
        s7,
        "Slide 7: Progressive Fault Robustness Sweeps (0% to 100% Severity)",
        "Accuracy & Epistemic Uncertainty Response Under Multiplicative Bias, Gaussian Noise, and Sensor Channel Dropout",
    )
    sweep_headers = ["Fault Type & Severity", "Post-HPO EDL Acc", "Post-HPO EDL Uncert", "3-CNN Ensemble Acc", "3-CNN Ensemble Uncert"]
    sweep_rows = [
        ["Nominal Clean (0% Fault)", "96.32%", "11.37%", "98.21%", "26.86%"],
        ["Multiplicative Bias (20%)", "87.97%", "60.41%", "96.04%", "28.31%"],
        ["Multiplicative Bias (60%)", "17.75%", "99.94%", "41.88%", "31.59%"],
        ["Multiplicative Bias (100%)", "7.96%", "100.00%", "9.26%", "8.16% (Overconfident)"],
        ["Gaussian Noise (40%)", "93.90%", "15.22%", "96.95%", "32.13%"],
        ["Gaussian Noise (100%)", "67.84%", "39.11%", "69.59%", "48.10%"],
        ["Sensor Channel Dropout (20%)", "72.92%", "42.34%", "80.04%", "35.67%"],
        ["Sensor Channel Dropout (60%)", "28.80%", "88.07%", "40.55%", "44.69%"],
        ["Sensor Channel Dropout (100%)", "7.96%", "100.00%", "10.38%", "40.13%"],
    ]
    add_plain_table(s7, sweep_headers, sweep_rows, left=0.4, top=1.25, width=5.6, height=5.6, font_size=9)
    p_s7 = REPO_ROOT / "plots/full_scale/full_dataset_fault_sweeps_comparison.png"
    if p_s7.exists():
        s7.shapes.add_picture(str(p_s7), Inches(6.15), Inches(1.25), width=Inches(6.75))

    # =========================================================================
    # SLIDE 8: Sensor Modality Ablation Study (11 Modality Configurations)
    # =========================================================================
    s8 = add_blank_slide(prs)
    add_title(
        s8,
        "Slide 8: Sensor Modality Ablation Study (11 Modality Configurations)",
        "Evaluating Full Fusion, Primary Modalities (IMU vs. Proprioception), Sub-Modalities, and Leave-One-Modality-Out",
    )
    mod_headers = ["Modality Configuration", "Ch", "Clean Acc", "Macro F1", "ECE", "Brier", "U-Ratio", "OOD AUROC", "MFLOPs"]
    mod_rows = [
        ["All Sensors (IMU + Pro)", "10", "96.32%", "0.9425", "0.0551", "0.0721", "7.63x", "0.9776", "2.624"],
        ["Without Gyroscope (Accel + Pro)", "7", "95.72%", "0.9379", "0.1015", "0.1078", "3.86x", "0.9783", "2.528"],
        ["Without Wheel Velocity (IMU + Cur)", "8", "95.41%", "0.9293", "0.1202", "0.1259", "3.67x", "0.9720", "2.560"],
        ["Without Motor Current (IMU + Vel)", "8", "93.51%", "0.9066", "0.1611", "0.1796", "2.87x", "0.9638", "2.560"],
        ["IMU Only (Gyro + Accel)", "6", "92.56%", "0.8918", "0.1611", "0.1874", "2.67x", "0.9680", "2.496"],
        ["IMU Accelerometer Only (ax,ay,az)", "3", "91.34%", "0.8728", "0.1629", "0.2103", "2.58x", "0.9637", "2.400"],
        ["Without Accelerometer (Gyro + Pro)", "7", "89.83%", "0.8570", "0.1742", "0.2324", "2.55x", "0.9586", "2.528"],
        ["Proprioception Only (Cur + Vel)", "4", "84.50%", "0.7800", "0.2048", "0.3030", "2.27x", "0.9609", "2.432"],
        ["Motor Current Only (curL, curR)", "2", "77.97%", "0.6745", "0.2748", "0.4288", "1.52x", "0.9391", "2.368"],
        ["IMU Gyroscope Only (wx, wy, wz)", "3", "71.31%", "0.6413", "0.2644", "0.5144", "1.56x", "0.7893", "2.400"],
        ["Wheel Velocity Only (velL, velR)", "2", "62.96%", "0.5011", "0.3498", "0.7006", "1.09x", "0.8083", "2.368"],
    ]
    add_plain_table(s8, mod_headers, mod_rows, left=0.4, top=1.25, width=5.8, height=5.8, font_size=8)
    p_s8 = REPO_ROOT / "plots/ablation/sensor_modality_ablation_study.png"
    if p_s8.exists():
        s8.shapes.add_picture(str(p_s8), Inches(6.3), Inches(1.25), width=Inches(6.6))

    # =========================================================================
    # SLIDE 9: All 10 Individual Sensor Channels Ablation Study
    # =========================================================================
    s9 = add_blank_slide(prs)
    add_title(
        s9,
        "Slide 9: All 10 Individual Channels — Standalone (1ch), LOCO (9ch) & Zero-Shot Dropout",
        "Ranking Every Channel by Standalone Predictive Power, Leave-One-Channel-Out Impact, and Runtime Failure Criticality",
    )
    ch_headers = ["Channel", "Modality / Unit", "1-Ch Acc", "1-Ch F1", "LOCO (9ch) Acc", "LOCO dAcc", "Zero-Shot Drop Acc", "Zero-Shot Uncert"]
    ch_rows = [
        ["ay", "IMU Lateral Accel (m/s^2)", "82.81%", "0.7748", "95.23%", "-1.09%", "90.28%", "13.23%"],
        ["az", "IMU Vertical Accel (m/s^2)", "80.64%", "0.7367", "95.90%", "-0.42%", "7.96% (Critical)", "100.00%"],
        ["ax", "IMU Longitud. Accel (m/s^2)", "79.45%", "0.7277", "95.41%", "-0.91%", "89.83%", "17.43%"],
        ["wx", "IMU Roll Gyro (rad/s)", "72.92%", "0.6377", "96.18%", "-0.14%", "96.35%", "11.36%"],
        ["wy", "IMU Pitch Gyro (rad/s)", "68.43%", "0.5819", "96.18%", "-0.14%", "96.42%", "11.33%"],
        ["curR", "Right Motor Current (A)", "62.29%", "0.5238", "95.48%", "-0.84%", "61.73%", "52.98%"],
        ["wz", "IMU Yaw Gyro (rad/s)", "62.26%", "0.4956", "96.04%", "-0.28%", "95.26%", "13.18%"],
        ["curL", "Left Motor Current (A)", "56.72%", "0.4296", "95.41%", "-0.91%", "85.34%", "31.84%"],
        ["velR", "Right Wheel Velocity (m/s)", "38.72%", "0.3317", "95.93%", "-0.39%", "95.30%", "12.12%"],
        ["velL", "Left Wheel Velocity (m/s)", "24.45%", "0.2417", "96.00%", "-0.32%", "94.14%", "14.04%"],
    ]
    add_plain_table(s9, ch_headers, ch_rows, left=0.4, top=1.25, width=5.8, height=5.8, font_size=8)
    p_s9 = REPO_ROOT / "plots/ablation/individual_channel_ablation_study.png"
    if p_s9.exists():
        s9.shapes.add_picture(str(p_s9), Inches(6.3), Inches(1.25), width=Inches(6.6))

    # =========================================================================
    # SLIDE 10: Standardized Compute Tracking & Project Conclusions
    # =========================================================================
    s10 = add_blank_slide(prs)
    add_title(
        s10,
        "Slide 10: Compute & Latency Profiling Summary and Key Conclusions",
        "Standardized Profiling Across Model Architectures and Sensor Channel Counts (1.0s Window @ 100 Hz)",
    )
    comp_headers = [
        "Model / Configuration",
        "Active Channels",
        "Total Params",
        "Disk Size (KB)",
        "MACs / Win",
        "MFLOPs / Win",
        "Mean Latency",
        "P95 Latency",
        "Throughput (win/s)",
        "Real-Time Factor (RTF)",
    ]
    comp_rows = [
        ["Single-Channel EDL (1ch)", "1", "44,229", "241.05 KB", "1.168 M", "2.336", "0.565 ms", "0.640 ms", "1,770 win/s", "0.000565 (1,770x RT)"],
        ["Proprioception Only EDL (4ch)", "4", "44,709", "242.92 KB", "1.216 M", "2.432", "0.589 ms", "0.665 ms", "1,697 win/s", "0.000589 (1,697x RT)"],
        ["IMU Only EDL (6ch)", "6", "45,029", "244.17 KB", "1.248 M", "2.496", "0.580 ms", "0.652 ms", "1,724 win/s", "0.000580 (1,724x RT)"],
        ["LOCO 9-Channel EDL (9ch)", "9", "45,509", "246.05 KB", "1.296 M", "2.592", "0.585 ms", "0.658 ms", "1,709 win/s", "0.000585 (1,709x RT)"],
        ["Full Baseline EDL (10ch)", "10", "45,669", "178.39 KB", "1.295 M", "2.590", "0.267 ms", "0.313 ms", "3,740 win/s", "0.000267 (3,740x RT)"],
        ["Post-HPO Fine-Tuned EDL (10ch)", "10", "45,669", "246.67 KB", "1.312 M", "2.624", "0.565 ms", "0.632 ms", "1,769 win/s", "0.000565 (1,769x RT)"],
        ["3-CNN Deep Ensemble (10ch)", "10", "137,007 (3.0x)", "535.19 KB", "3.884 M", "7.769 (2.96x)", "0.818 ms", "0.946 ms", "1,222 win/s", "0.000818 (1,222x RT)"],
    ]
    add_plain_table(s10, comp_headers, comp_rows, left=0.5, top=1.25, width=12.3, height=3.2, font_size=9)

    add_bullet_box(
        s10,
        [
            (
                "Key Project Conclusions",
                [
                    "1. Calibration & OOD Superiority: Optuna HPO on Fine-Tuned EDL achieves 96.32% clean accuracy, 0.0551 ECE (-80.3%), 0.0721 Brier score (-68.3%), 7.63x Error Uncertainty Ratio, 90.97% OOD uncertainty (>90% target), and 0.9684 OOD AUROC (vs. 0.5424 for 3-CNN Ensemble).",
                    "2. Sensor Modality Synergy: Combining 100 Hz IMU (92.56% alone) with 6.5 Hz Proprioception (84.50% alone) yields +3.76% accuracy gain (96.32%) and cuts calibration error by 3x. Linear accelerometers (ay 82.81%, az 80.64%, ax 79.45%) are the strongest individual channels.",
                    "3. Fault Detection & Real-Time Efficiency: When critical channels fail at runtime (e.g., vertical accelerometer az zero-shot dropout), Fine-Tuned EDL immediately flags 100.0% epistemic uncertainty while running in 0.565 ms/window (3.0x fewer parameters and 2.96x fewer FLOPs than the 3-CNN Deep Ensemble).",
                ],
            ),
        ],
        left=0.5,
        top=4.65,
        width=12.3,
        height=2.5,
        font_size=11,
    )

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    prs.save(output_path)
    print(f"Successfully generated 10-slide blank presentation: {output_path} (Total slides: {len(prs.slides)})")


if __name__ == "__main__":
    build_presentation()
