# Project Structure Guide — BorealTC Husky A200 Uncertainty Study

This repository builds on the original **BorealTC** dataset and code (`norlab-ulaval/BorealTC`) to study terrain classification and uncertainty estimation for the Clearpath Husky A200 robot using **only the BorealTC dataset (`data/borealtc/`)**.

All original files from the BorealTC authors are left untouched in their original locations so upstream benchmarks remain easy to reproduce and compare.

---

## 1. Folder Layout

```text
BorealTC/
├── src/                               # Reusable core building blocks (importable library)
│   ├── __init__.py
│   ├── husky_dataloader.py            # Reads, time-aligns (100 Hz), and slices Husky A200 CSVs
│   ├── edl_model.py                   # Single-pass Evidential 1D-CNN & safety-gated fine-tuned model
│   ├── deep_ensemble_model.py         # 3-model Deep Ensemble 1D-CNN baseline
│   ├── fault_injection.py             # Simulated sensor faults (bias, noise, channel dropout)
│   └── compute_tracker.py             # Measures model size, math operations, speed, and memory
│
├── experiments/                       # Runnable study scripts
│   ├── mvp/                           # Fast 10-run prototype studies (427 1-second windows)
│   │   ├── print_husky_data.py        # Quick data sanity check & shape printout
│   │   ├── train_edl.py               # Train initial prototype Evidential model
│   │   ├── fine_tune_edl.py           # Fine-tune prototype model for >90% fault uncertainty
│   │   ├── evaluate_edl.py            # Evaluate prototype accuracy, calibration, and speed
│   │   ├── evaluate_faults.py         # Sweep simulated sensor faults from 0% to 100%
│   │   ├── benchmark_ensemble_vs_edl.py # Prototype comparison: Evidential vs. 3-model Ensemble
│   │   ├── iso_param_compute_mvp.py   # Equal-size compute-time comparison (prototype)
│   │   └── plot_and_evaluate_all.py   # Generates convergence, detection, and sensor plots
│   └── full_scale/                    # Complete 71-run studies (14,253 1-second windows)
│       ├── scale_full_dataset_benchmark.py   # Full comparison: Evidential vs. 3-model Ensemble
│       ├── optimize_edl_hyperparameters.py   # Automated tuning to improve calibration & fault detection
│       ├── sensor_ablation_study.py          # Sensor group and 10 individual channel importance study
│       ├── iso_param_compute_full.py         # Equal-size compute-time comparison (full dataset)
│       └── evaluate_indistribution_baselines.py # Clean no-fault baselines vs. original BorealTC 2D-CNN
│
├── notebooks/                         # Interactive walkthrough notebooks & generator
│   ├── MVP_Husky_EDL_Workflow.ipynb
│   ├── Full_Scale_Husky_EDL_Workflow.ipynb
│   └── generate_validation_notebooks.py
│
├── presentations/                     # Project slide deck & generator script
│   ├── BorealTC_Husky_EDL_Presentation.pptx
│   └── generate_project_ppt.py
│
├── checkpoints/                       # Saved trained model weights
│   ├── mvp/                           # Prototype saved models & split metadata
│   ├── full_scale/                    # Full-dataset saved models (including equal-size models)
│   └── mamba_*.ckpt                   # Original BorealTC authors' saved models (untouched)
│
├── metrics/                           # Saved numerical result tables (JSON and CSV)
│   ├── mvp/                           # Prototype experiment results
│   ├── full_scale/                    # Full-dataset benchmark & tuning results
│   ├── ablation/                      # Sensor group & channel importance results
│   ├── compute/                       # Speed, memory, and equal-size compute reports
│   ├── indistribution/                # Clean no-fault comparison against original BorealTC 2D-CNN
│   └── baseline/, combined/, husky/, ... # Original BorealTC authors' metrics (untouched)
│
├── plots/                             # Saved charts and figures (PNG)
│   ├── mvp/                           # Prototype figures
│   ├── full_scale/                    # Full-dataset benchmark, fault sweep, and tuning charts
│   ├── ablation/                      # Sensor group & individual channel charts
│   ├── compute/                       # Equal-size speed and scaling charts
│   └── indistribution/                # Clean no-fault baseline comparison figure
│
└── data/borealtc/                     # Raw BorealTC sensor recordings (ONLY dataset used)
```

---

## 2. How to Run Scripts

Run all commands from the top-level `BorealTC/` repository folder:

```bash
# Quick data inspection (prototype subset)
python3 experiments/mvp/print_husky_data.py

# Evaluate saved prototype Evidential model
python3 experiments/mvp/evaluate_edl.py

# Measure saved model speed and size
python3 src/compute_tracker.py

# Re-run and verify both walkthrough notebooks
python3 notebooks/generate_validation_notebooks.py

# Rebuild the 10-slide PowerPoint presentation from current plots
python3 presentations/generate_project_ppt.py

# Full-scale experiments
python3 experiments/full_scale/scale_full_dataset_benchmark.py
python3 experiments/full_scale/optimize_edl_hyperparameters.py
python3 experiments/full_scale/sensor_ablation_study.py
python3 experiments/full_scale/iso_param_compute_full.py
python3 experiments/full_scale/evaluate_indistribution_baselines.py
```

---

## 3. Original BorealTC Authors' Files (Untouched)

To keep our work cleanly separated from the original paper's code, all upstream files stay in their original locations, including `borealtc.py`, `cnn_train.py`, `cnn_train_concat.py`, `cnn_optuna_tuning.py`, `mamba_*.py`, `utils/`, `analysis/`, `borealtc_results/`, `tests/`, `slurm-scripts/`, `borealtc_slurm-scripts/`, `run_inference.ipynb`, and `data_visualization.ipynb`.
