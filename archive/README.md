# Archived Prior Work

This folder keeps earlier experiments and personal edits safe and easy to inspect, while keeping them separate from the fresh rebuild of the active `main` branch.

## Why This Archive Exists

To make sure every new result is built on a clean, verified foundation, the `main` branch was reset to the original **BorealTC** repository released with LaRocque et al. (*"Proprioception Is All You Need: Terrain Classification for Boreal Forests"*, IEEE/RSJ International Conference on Intelligent Robots and Systems [IROS], 2024; upstream commit `0146dcd9fa08c34a9075a80448ac04c0a947b568`).

Two clear rules govern the fresh `main` branch:

1. **BorealTC data only (`data/borealtc/`):** Our focus is strictly on the BorealTC robot sensor recordings collected with the Clearpath Husky robot. The separate Vulpi terrain dataset (`data/vulpi/`) was removed from `main` so no script can accidentally load or mix in Vulpi recordings.
2. **Clean separation between active work and earlier work:** Keeping earlier code, saved models, and personal 2025 scripts inside `archive/` preserves 100% of that work without mixing it into the original authors' top-level files or into the fresh validation and prototype folders.

Every file inside this archive was extracted directly from Git history without modification, so every byte matches its original snapshot.

---

## Folder 1: `archive/prior_1d_edl_study/` (75 files)

**Original snapshot:** Commit `4d3a12574cef7a4e6fb24ad2646df281fd67ee2e` (`4d3a125`).

This folder preserves the complete earlier study that explored:
- **1D Convolutional Neural Networks (1D-CNN):** Models that read raw time-ordered sensor signals directly along time, rather than converting them into 2D frequency pictures first.
- **Evidential Deep Learning (EDL) and Deep Ensembles:** Methods that not only predict which terrain the robot is driving on, but also estimate how confident or uncertain the model is (for example, when a sensor fails or encounters unfamiliar conditions).
- Both the **10-run early prototype (Minimum Viable Product, or MVP)** and the **full-scale (71-run)** experiments.

### Contents (75 files total)
- `PROJECT_STRUCTURE.md` (1 file) — Overview map from the earlier repository organization.
- `src/` (6 files) — Core Python modules for loading Husky robot runs (`husky_dataloader.py`), defining the 1D-CNN and uncertainty models (`edl_model.py`, `deep_ensemble_model.py`), simulating sensor faults (`fault_injection.py`), and measuring compute cost (`compute_tracker.py`).
- `experiments/` (16 files) — Scripts that trained, tuned, benchmarked, and evaluated the earlier 10-run prototype (`experiments/mvp/`) and full-scale (`experiments/full_scale/`) studies.
- `notebooks/` (3 files) — Interactive walkthrough notebooks (`MVP_Husky_EDL_Workflow.ipynb`, `Full_Scale_Husky_EDL_Workflow.ipynb`) and their generator script.
- `presentations/` (2 files) — Summary slide deck (`BorealTC_Husky_EDL_Presentation.pptx`) and slide-generation script.
- `checkpoints/` (10 files) — Saved trained model weights and test-split files (`5` files in `checkpoints/mvp/` and `5` files in `checkpoints/full_scale/`).
- `metrics/` (22 files) — Saved numerical result tables across `mvp/`, `full_scale/`, `ablation/`, `compute/`, and `indistribution/`.
- `plots/` (15 files) — Saved charts and comparison figures across `mvp/`, `full_scale/`, `ablation/`, `compute/`, and `indistribution/`.

---

## Folder 2: `archive/manual_2025_edits/` (10 files)

**Original snapshot:** Commit `25c5011b876abaf4482023067104081470af51ca` (`25c5011`).

This folder preserves the personal scripts, notebooks, and configuration tweaks created manually in November 2025 while exploring BorealTC and running training jobs on the PACE university computing cluster.

### Contents (10 files total)
- **Added personal files (6 files):**
  - `data_visualization.ipynb` — Personal notebook for plotting and inspecting the sensor data.
  - `model_inference.py` — Standalone script for running predictions with a trained model.
  - `run_inference.ipynb` — Notebook for running model predictions (formatted for Google Colab).
  - `slurm-scripts/slurm_train_borealtc_cnn.sbatch` — Batch job script for launching BorealTC CNN training on the PACE cluster (Slurm is the cluster job scheduler).
  - `results/results.txt` and `slurm-scripts/slurm-scripts.txt` — Short personal notes documenting where PACE outputs and scripts belonged.
- **Modified versions of original BorealTC files (4 files):**
  - `analysis/tsne.ipynb` — Updated notebook that visualized learned model features using t-SNE (a technique that projects high-dimensional patterns onto a 2D map) with updated file paths and saved outputs.
  - `requirements.txt` and `requirements-lock.txt` — Python package lists with GPU-only Mamba packages commented out so dependencies could install on the cluster environment.
  - `utils/models.py` — Version of the model definitions with the GPU-only `mamba_ssm` import commented out.

### Note on Original `results/` and `slurm-scripts/` Folders
In commit `25c5011`, the original authors' `results/` folder (122 files) and `slurm-scripts/` folder (14 files) had been renamed to `borealtc_results/` and `borealtc_slurm-scripts/`: all 122 files in `borealtc_results/` and 13 of 14 files in `borealtc_slurm-scripts/` were byte-identical to upstream `0146dcd`, while 1 file (`slurm_train_borealtc_cnn.sh`) differed only by a single trailing space on line 4 (`#SBATCH --time=4-00:00 `). On the fresh `main` branch, both folders are already restored cleanly at their original top-level paths (`results/` and `slurm-scripts/`) directly from commit `0146dcd`, so they were not duplicated inside `archive/manual_2025_edits/`.

---

## Reference

- D. LaRocque, W. Guimont-Martin, D.-A. Duclos, P. Giguère, and F. Pomerleau, *"Proprioception Is All You Need: Terrain Classification for Boreal Forests,"* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024, doi: `10.1109/IROS58592.2024.10801407`. Upstream repository: `norlab-ulaval/BorealTC` (commit `0146dcd9fa08c34a9075a80448ac04c0a947b568`).
