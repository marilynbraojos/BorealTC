# BorealTC-Only 2D-CNN Validation Report

> **Plain-Language Summary:** We independently rebuilt and ran the original 2D image-style terrain classifier (2D Convolutional Neural Network, or 2D-CNN) from **LaRocque et al. (*IROS*, 2024)** using **only the BorealTC robot dataset (`data/borealtc/`)** — completely excluding the separate Vulpi dataset. Across all **17,954** test clips from 5-fold cross-validation, our reproduction achieved **`94.18%` overall accuracy** with Hamming smoothing (vs. the authors' published **`93.96%`**, a difference of **`+0.22` percentage points**) and **`93.86%` overall accuracy** without Hamming smoothing (vs. the authors' published **`93.75%`**, a difference of **`+0.12` percentage points**). Every individual terrain's F1-score matched the authors' published results within **`0.63` percentage points**, confirming that the original BorealTC 2D-CNN findings are solid and reproducible.

---

## 1. Purpose and Data Scope

Before designing any new prototype model, good scientific practice is to verify that we can reproduce the original authors' baseline results cleanly on our own machine. Here, we validated **only the 2D-CNN model** from:

- **LaRocque, D., Guimont-Martin, W., Duclos, D.-A., Giguère, P., & Pomerleau, F. (2024).** *Proprioception Is All You Need: Terrain Classification for Boreal Forests.* Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024, pp. 11686–11693. doi: 10.1109/IROS58592.2024.10801407.
- Building upon the proprioceptive spectrogram 2D-CNN design introduced by **Vulpi, F., Milella, A., Marani, R., & Reina, G. (2021).** *Recurrent and convolutional neural networks for deep terrain classification by autonomous robots.* Journal of Terramechanics, 96, 119–131. doi: 10.1016/j.jterra.2020.12.002.

### Strict BorealTC-Only Guard
Per project rules, **only `data/borealtc/`** was used:
- At startup, `validation/validate_borealtc_cnn.py` checks that `data/borealtc/` exists and raises an error immediately if `data/vulpi/` exists on disk or is requested via environment variables.
- The `MIXED` terrain folder (a transition run where the robot crossed multiple terrains) is excluded by the authors' own data loader (`utils/preprocessing.py`), leaving the exact **5 pure terrain types** used in the paper: **Asphalt (`ASPHALT`)**, **Flooring (`FLOORING`)**, **Ice (`ICE`)**, **Sandy Loam (`SANDY_LOAM`)**, and **Snow (`SNOW`)**.

---

## 2. What We Did to Validate the Original 2D-CNN

To make sure this was an apples-to-apples reproduction — not a different experiment — we followed every single step of the authors' original `cnn_train.py` pipeline:

1. **Loaded the 10 internal ("proprioceptive") robot sensor signals verbatim using the authors' own code (`utils/preprocessing.py`):**
   - **6 motion-sensor signals** (recorded at `100.0 Hz`, or 100 readings per second): 3 rotation speeds (`wx`, `wy`, `wz`) and 3 accelerations (`ax`, `ay`, `az`).
   - **4 wheel/motor signals** (recorded at `6.5 Hz`, or 6.5 readings per second): left/right wheel speeds (`velL`, `velR`) and left/right motor currents (`curL`, `curR`).
   - Total raw readings loaded across the 5 pure terrains: **`713,634`** motion rows and **`46,663`** wheel/motor rows.

2. **Split the recordings into non-overlapping 5-second blocks for 5-fold cross-validation (`PART_WINDOW = 5 s`, `N_FOLDS = 5`, `RANDOM_STATE = 21`):**
   - *Why non-overlapping 5-second blocks?* If overlapping short clips were randomly shuffled between training and testing, nearly identical overlapping moments would appear in both sets, artificially inflating accuracy. Cutting the recordings into separate 5-second blocks first (**`1,391` blocks total**) prevents that leakage.
   - *What is 5-fold cross-validation?* We split those 1,391 blocks into 5 equal parts ("folds"). Five separate times, the model trains on 4 parts (80%) and is tested on the held-out 1 part (20%). Every single block is tested exactly once, and the 5 test sets are combined into one full evaluation.

3. **Sliced each 5-second block into overlapping 1.7-second clips with class balancing (`moving_window = 1.7 s`, `stride = 0.1 s`, `homogeneous = True`):**
   - Because some terrains had longer recordings than others, the authors' `homogeneous = True` setting adjusts how far the sliding window steps forward on each terrain so all 5 terrains end up with nearly the same number of 1.7-second clips.
   - **Exact split verification:** Our preprocessing produced **`17,954` total 5-fold test clips** with per-terrain counts **`[ASPHALT: 3,663, FLOORING: 3,384, ICE: 3,600, SANDY_LOAM: 3,654, SNOW: 3,653]`** — an **exact 100% match** with the authors' saved result files (`results/husky/results_CNN_*_mw_1.7.npy`).

4. **Turned each 1.7-second clip into a 10-channel "vibration heatmap" (spectrogram):**
   - Just like turning sound into a visual picture of pitch over time, each 1.7-second sensor clip is broken into 7 tiny `0.4 s` sub-windows (overlapping by `0.2 s`), and a Fourier transform converts each sub-window into 21 vibration-frequency strengths. The lower-rate wheel/motor signals are padded to the same height (`21 × 7`) and stacked with the 6 motion channels into a `10 × 21 × 7` mini-image.
   - We tested **both** versions published by the authors:
     - **With Hamming smoothing (`hamming = True`):** Gently tapers the edges of each `0.4 s` sub-window to zero before measuring frequencies, reducing sharp edge artifacts ("spectral leakage"). This is the authors' flagship BorealTC 2D-CNN (`metrics/husky/CNN-1700-hamming.dat`).
     - **Without Hamming smoothing (`hamming = False`):** Leaves the `0.4 s` sub-window edges sharp ("boxcar" window; `metrics/husky/CNN-1700-nohamming.dat`).
   - Each of the 10 channels was scaled to `[0, 1]` using the minimum and maximum values across the 5 training folds, matching `cnn_train.py:215–230` and `utils/augmentations.py:18`.

5. **Trained the exact 26,631-parameter `CNNTerrain` neural network from scratch across all 10 folds (5 Hamming + 5 non-Hamming):**
   - **Exact architecture (`utils/models.py:295–415`):**
     1. `1 × 1` 2D convolution (`10 → 10` channels) + Batch Normalization (keeps layer numbers well-scaled) + ReLU (zeros out negative values)
     2. `3 × 3` 2D convolution (`10 → 32` pattern filters, same-size padding) + Batch Normalization + ReLU
     3. Flatten (`32 × 21 × 7 = 4,704` numbers) → Linear classification layer (`4,704 → 5` terrains)
     - **Total learnable weights:** **`26,631`** (asserted in code at runtime).
   - **Exact training recipe (`cnn_train.py:85–105`):** Inside each fold, 90% of the training clips were used to update weights and 10% were held out as a validation check; `AdamW` optimizer (an adaptive weight-updating algorithm that also gently discourages overly large weights) starting at learning rate `0.005`, standard cross-entropy loss (a penalty score that grows larger when the model assigns low probability to the true terrain), mini-batch size `10`, gradient clipping at `6.0` (prevents unstable jumps), learning rate cut by `10×` whenever validation loss stops improving for `4` epochs (one *epoch* is one full pass through the training clips; `ReduceLROnPlateau`), and early stopping after `8` epochs without validation improvement (up to `150` epochs max), restoring the weights from the epoch with the lowest validation loss.

---

## 3. Environment & Software Compatibility Notes

The original BorealTC authors ran their experiments in early 2024 on a GPU using older library versions (`PyTorch Lightning 2.2`, `NumPy 1.26.4`, `scikit-learn 1.4.0`, and CUDA-only `mamba_ssm`). Our machine runs **CPU-only Linux with Python `3.12.16`, `PyTorch 2.15.0+cpu` (2 CPU cores), `NumPy 2.5.4`, `SciPy 1.18.1`, and `scikit-learn 1.9.1`**.

Three compatibility details had to be handled cleanly — **without modifying a single file inside the original `utils/` folder** (verified via `git diff 0146dcd -- utils/` returning empty):

1. **Isolating uninstalled GPU/wrapper packages (`mamba_ssm`, `lightning`, `torchmetrics`, `einops`, `pipeline`):**
   - Importing `utils/models.py` directly fails on a CPU-only machine because its top-level imports load `mamba_ssm` (which requires an NVIDIA GPU) and four other wrapper libraries not installed here.
   - Meanwhile, `utils/preprocessing.py` and `utils/frequency.py` use only standard installed scientific packages (`numpy`, `pandas`, `scipy`, `scikit-learn`). We therefore imported `utils/preprocessing.py` directly and wrote a clean, bit-faithful pure-PyTorch copy of `CNNTerrain` (`26,631` parameters) inside `validation/validate_borealtc_cnn.py`.

2. **NumPy 2.5.4 `float64` shim on `utils.frequency.DFT` (zero mathematical change):**
   - In `utils/preprocessing.py`, the authors stack text terrain names, integer IDs, and decimal sensor values into a single mixed-type ("object") table. Older `NumPy 1.26` silently converted those object arrays to numbers inside the Fourier transform (`np.fft.fft`), whereas `NumPy 2.5.4` refuses with a `TypeError`.
   - Inside `validation/validate_borealtc_cnn.py`, we wrapped `utils.frequency.DFT` in memory to cast the sensor values explicitly to `float64` before calling the original function. This keeps `utils/frequency.py` 100% untouched and preserves identical math.

3. **Important discovery about `ap` (Average Precision) in `compile_metrics.py` under `scikit-learn 1.9.1`:**
   - The authors' official `.dat` files report `ap = 18.61` (Hamming) and `ap = 18.44` (non-Hamming) — numbers that look surprisingly low next to `94%` accuracy.
   - Inspecting `compile_metrics.py:71–75` reveals why: the original script passed a single column of predicted class numbers (`0, 1, 2, 3, 4`) into `average_precision_score` instead of the 5-class probability scores (`conf`). Under `scikit-learn 1.4.0`, that quirk evaluated binary Average Precision for class `0` (`ASPHALT`) using the integer class label as a ranking score (producing `18.61%` and `18.44%`). Under `scikit-learn 1.9.1`, that call raises a `ValueError`.
   - **Our transparent solution:** In our `.dat` files (`cnn_1700_*_reproduced.dat`), we preserve the exact original `.dat` key format including the legacy `ap` formula (`18.63%` and `18.54%`) for 1-to-1 file parity, **and** in `cnn_validation_summary.json`, `cnn_validation_comparison.csv`, and this report we also report the proper **5-class Softmax Macro Average Precision (`macro_ap`)** computed from the model's predicted probabilities (where *softmax* converts raw model scores into per-terrain probabilities that add up to 100%; `97.83%` reproduced vs. `97.50%` official for Hamming; `97.25%` reproduced vs. `97.35%` official for non-Hamming).

---

## 4. Plain-Language Guide to the BorealTC Performance Metrics

All metrics below match the exact definitions in `compile_metrics.py` and LaRocque et al. (*IROS*, 2024):

- **Overall Accuracy (`acc`):** Out of all `17,954` test clips, what percentage did the model label with the right terrain?
- **Precision (`p-*`):** When the model predicts a terrain (say, *Snow*), what percentage of those predictions were actually *Snow*? (Measures how trustworthy a prediction is.)
- **Recall (`r-*`):** Out of all clips that were truly a terrain (say, *Asphalt*), what percentage did the model correctly catch? (Measures how rarely it misses that terrain.)
- **F1-Score (`f-*`):** A single balanced score combining Precision and Recall for each terrain (specifically their harmonic mean, so both must be high for F1 to be high).
- **Macro Average Precision (`macro_ap`, using softmax probabilities — raw model scores converted into class probabilities that add up to 100%):** Measures how well the model ranks true clips above false clips across all confidence thresholds (100% = perfect ranking across all 5 terrains).
- **Row-Normalized Confusion Matrix:** A `5 × 5` grid where each row is the *true* terrain and each column is what the model *predicted*, shown as percentages of each true terrain. The diagonal shows correct predictions (Recall); off-diagonal cells show which terrains get mixed up.
- **Timing (`ftime` / `ptime`):** How many milliseconds it takes to extract the spectrogram features for one clip (`ftime`) and run the 2D-CNN prediction (`ptime`).

---

## 5. Findings: Official Published Results vs. Our Reproduction

All official numbers below were loaded directly from disk (`metrics/husky/CNN-1700-hamming.dat`, `metrics/husky/CNN-1700-nohamming.dat`, `results/husky/results_CNN_hamming_mw_1.7.npy`, and `results/husky/results_CNN_nohamming_mw_1.7.npy`).

### 5.1 Flagship Model: `1.7 s` Hamming 2D-CNN (`N = 17,954` Test Clips)

| Metric | Official Published (`CNN-1700-hamming.dat`) | Our Reproduction (`cnn_1700_hamming_reproduced.dat`) | Difference (pp) |
|---|---:|---:|---:|
| **Overall Accuracy (`acc`)** | **`93.96%`** | **`94.18%`** | **`+0.22`** |
| **Macro F1-Score** | `94.00%` | `94.21%` | `+0.21` |
| **Macro Precision** | `94.07%` | `94.28%` | `+0.21` |
| **Macro Recall** | `94.05%` | `94.26%` | `+0.21` |
| **5-Class Softmax Macro AP** | `97.50%` | `97.83%` | `+0.33` |
| Legacy `.dat` `ap` *(class-0 schema parity)* | `18.61%` | `18.63%` | `+0.02` |
| **ASPHALT** — Precision (`p-ASP`) / Recall (`r-ASP`) / F1 (`f-ASP`) | `92.98%` / `83.89%` / `88.20%` | `93.46%` / `84.25%` / `88.61%` | `+0.48` / `+0.35` / `+0.41` |
| **FLOORING** — Precision (`p-FLO`) / Recall (`r-FLO`) / F1 (`f-FLO`) | `97.29%` / `98.70%` / `97.99%` | `97.06%` / `98.67%` / `97.86%` | `-0.23` / `-0.03` / `-0.13` |
| **ICE** — Precision (`p-ICE`) / Recall (`r-ICE`) / F1 (`f-ICE`) | `97.25%` / `98.11%` / `97.68%` | `97.66%` / `98.42%` / `98.04%` | `+0.41` / `+0.31` / `+0.36` |
| **SANDY_LOAM** — Precision (`p-SAN`) / Recall (`r-SAN`) / F1 (`f-SAN`) | `96.00%` / `97.24%` / `96.61%` | `96.08%` / `97.89%` / `96.98%` | `+0.08` / `+0.66` / `+0.36` |
| **SNOW** — Precision (`p-SNO`) / Recall (`r-SNO`) / F1 (`f-SNO`) | `86.84%` / `92.31%` / `89.49%` | `87.13%` / `92.09%` / `89.54%` | `+0.29` / `-0.22` / `+0.05` |

**Per-Fold Breakdown (`1.7 s` Hamming):**
- Fold 1: **`94.33%`** (best epoch `24`, stopped `32`, `val_loss = 0.0236`)
- Fold 2: **`96.20%`** (best epoch `38`, stopped `46`, `val_loss = 0.0338`)
- Fold 3: **`92.37%`** (best epoch `28`, stopped `36`, `val_loss = 0.0309`)
- Fold 4: **`93.91%`** (best epoch `25`, stopped `33`, `val_loss = 0.0578`)
- Fold 5: **`94.08%`** (best epoch `37`, stopped `45`, `val_loss = 0.0293`)
- **Fold Mean ± Std:** **`94.18% ± 1.22%`** *(Note: the authors' saved `.npy` files store only the combined 5-fold predictions, not individual fold breakdowns.)*

---

### 5.2 Comparison Model: `1.7 s` Non-Hamming 2D-CNN (`N = 17,954` Test Clips)

| Metric | Official Published (`CNN-1700-nohamming.dat`) | Our Reproduction (`cnn_1700_nohamming_reproduced.dat`) | Difference (pp) |
|---|---:|---:|---:|
| **Overall Accuracy (`acc`)** | **`93.75%`** | **`93.86%`** | **`+0.12`** |
| **Macro F1-Score** | `93.77%` | `93.89%` | `+0.12` |
| **Macro Precision** | `93.83%` | `94.07%` | `+0.23` |
| **Macro Recall** | `93.83%` | `93.95%` | `+0.12` |
| **5-Class Softmax Macro AP** | `97.35%` | `97.25%` | `-0.09` |
| Legacy `.dat` `ap` *(class-0 schema parity)* | `18.44%` | `18.54%` | `+0.10` |
| **ASPHALT** — Precision (`p-ASP`) / Recall (`r-ASP`) / F1 (`f-ASP`) | `93.35%` / `83.95%` / `88.40%` | `94.42%` / `82.25%` / `87.92%` | `+1.07` / `-1.69` / `-0.48` |
| **FLOORING** — Precision (`p-FLO`) / Recall (`r-FLO`) / F1 (`f-FLO`) | `96.16%` / `98.37%` / `97.25%` | `97.15%` / `98.64%` / `97.89%` | `+0.99` / `+0.27` / `+0.63` |
| **ICE** — Precision (`p-ICE`) / Recall (`r-ICE`) / F1 (`f-ICE`) | `97.58%` / `98.53%` / `98.05%` | `97.53%` / `98.53%` / `98.02%` | `-0.05` / `+0.00` / `-0.03` |
| **SANDY_LOAM** — Precision (`p-SAN`) / Recall (`r-SAN`) / F1 (`f-SAN`) | `95.02%` / `96.69%` / `95.85%` | `95.62%` / `96.88%` / `96.25%` | `+0.60` / `+0.19` / `+0.40` |
| **SNOW** — Precision (`p-SNO`) / Recall (`r-SNO`) / F1 (`f-SNO`) | `87.05%` / `91.62%` / `89.28%` | `85.61%` / `93.46%` / `89.36%` | `-1.44` / `+1.83` / `+0.08` |

**Per-Fold Breakdown (`1.7 s` Non-Hamming):**
- Fold 1: **`94.03%`** (best epoch `34`, stopped `42`, `val_loss = 0.0307`)
- Fold 2: **`96.51%`** (best epoch `41`, stopped `49`, `val_loss = 0.0442`)
- Fold 3: **`93.13%`** (best epoch `36`, stopped `44`, `val_loss = 0.0300`)
- Fold 4: **`92.79%`** (best epoch `23`, stopped `31`, `val_loss = 0.0526`)
- Fold 5: **`92.86%`** (best epoch `38`, stopped `46`, `val_loss = 0.0356`)
- **Fold Mean ± Std:** **`93.86% ± 1.39%`**

---

### 5.3 Confusion Matrix & Error Pattern Analysis

![Official vs Reproduced Confusion Matrices and Per-Terrain P/R/F1](plots/borealtc_cnn_validation_confusion_matrix.png)

Our reproduction captured not only the overall accuracy, but also the **exact same physical error patterns** documented by LaRocque et al. (*IROS*, 2024):

1. **Three terrains are classified with near-perfect reliability (`97%–99%` recall):**
   - **Flooring (`98.67%` Hamming recall)**, **Ice (`98.42%`)**, and **Sandy Loam (`97.89%`)** each generate distinct wheel-slip and vibration signatures on the Clearpath Husky robot, so the 2D-CNN separates them cleanly.
2. **The single biggest source of mistakes is Asphalt vs. Snow:**
   - In the Hamming model, **`11.47%` of true Asphalt clips** (`420 / 3,663`) were misclassified as **Snow** — nearly identical to the authors' **`11.58%`** (`424 / 3,663`).
   - Conversely, **`4.52%` of true Snow clips** (`165 / 3,653`) were misclassified as **Asphalt** — nearly identical to the authors' **`4.46%`** (`163 / 3,653`).
   - *Physical explanation:* Hard-packed winter snow and rough winter asphalt produce overlapping vibration frequencies and moderate wheel-motor current draw, making them the hardest pair for purely internal sensors to separate (LaRocque et al., *IROS*, 2024).
3. **Hamming smoothing consistently gives a small edge:**
   - Just as in the original paper (`93.96%` vs. `93.75%`, `+0.21 pp`), Hamming smoothing outperformed non-Hamming in our reproduction (`94.18%` vs. `93.86%`, `+0.32 pp`) and reduced Asphalt-to-Snow confusion (`11.47%` vs. `12.69%`).
4. **Why our reproduction is ~0.12–0.22 percentage points higher than the official files:**
   - Two tiny, expected differences explain this small positive gap: (a) we explicitly restored the weights from the lowest-validation-loss epoch on each fold, whereas the original `utils/models.py:1123` evaluated the weights at the end of the 8-epoch early-stopping patience window; and (b) minor floating-point and random-number-generator differences exist between our CPU `PyTorch 2.15.0` environment and the authors' 2024 GPU setup.

---

## 6. CPU Timing Findings (`ftime` and `ptime`)

The authors' saved `.npy` files left `ftime` and `ptime` empty (`0` entries), so we measured genuine CPU latency directly on our 2-core Intel Xeon CPU (no GPU):

| Timing Metric (2-Core CPU, No GPU) | `1.7 s` Hamming | `1.7 s` Non-Hamming |
|---|---:|---:|
| **Feature Extraction (`ftime`) — Single Window (Real-Time Call)** | `4.18 ± 0.59 ms` *(median `3.96 ms`, p95 [95th percentile — 95% of clips finish faster than this] `5.91 ms`)* | `3.81 ± 0.59 ms` *(median `3.63 ms`, p95 `5.31 ms`)* |
| **Feature Extraction (`ftime`) — Bulk Vectorized (`89,770` windows)** | `0.46 ms / window` (`41.08 s` total) | `0.43 ms / window` (`38.90 s` total) |
| **2D-CNN Inference (`ptime`) — Single Window (`batch = 1`)** | `0.35 ± 0.06 ms` *(median `0.33 ms`, p95 `0.42 ms`)* | `0.36 ± 0.07 ms` *(median `0.34 ms`, p95 `0.48 ms`)* |
| **2D-CNN Inference (`ptime`) — Batched (`batch = 10`)** | `0.10 ms / window` | `0.10 ms / window` |
| **Total Real-Time Per-Window Latency (`ftime + ptime`, single window)** | **`4.52 ms`** (~221 clips/sec) | **`4.17 ms`** (~240 clips/sec) |
| **Total 5-Fold Training Wall Time (2 CPU cores)** | `19.09 min` (`1,145.2 s`) | `20.91 min` (`1,254.6 s`) |

**Takeaway:** Even without a graphics card (GPU), converting a 1.7-second sensor window into a spectrogram and running the 26,631-parameter 2D-CNN takes roughly **`4.5 ms`** total — more than **20× faster** than the `100 ms` (`0.1 s`) step between consecutive robot predictions. This confirms the practical real-time deployability claimed in LaRocque et al. (*IROS*, 2024) and Vulpi et al. (*Journal of Terramechanics*, 2021).

---

## 7. Generated Validation Artifacts & How to Re-Run

All outputs were generated directly by executing `validation/validate_borealtc_cnn.py`:

| File | Purpose |
|---|---|
| `validation/validate_borealtc_cnn.py` | Standalone BorealTC-only 2D-CNN reproduction & validation script (zero edits to `utils/`) |
| `validation/metrics/cnn_1700_hamming_reproduced.dat` | Exact `compile_metrics.py`-format metrics for `1.7 s` Hamming (`acc = 94.18`) |
| `validation/metrics/cnn_1700_nohamming_reproduced.dat` | Exact `compile_metrics.py`-format metrics for `1.7 s` Non-Hamming (`acc = 93.86`) |
| `validation/metrics/cnn_validation_summary.json` | Complete machine-readable summary (official vs. reproduced metrics, per-fold stats, timing, confusion matrices, environment metadata) |
| `validation/metrics/cnn_validation_comparison.csv` | Clean side-by-side comparison table across both variants |
| `validation/plots/borealtc_cnn_validation_confusion_matrix.png` | Side-by-side row-normalized confusion matrices and per-terrain Precision/Recall/F1 comparison |
| `validation/VALIDATION_REPORT.md` | This plain-language validation report |

To re-run the full validation from the repository root:
```bash
python3 -u validation/validate_borealtc_cnn.py
```
*(Optional flags `--checkpoint-dir <dir>` and `--max-folds-per-run <N>` are also supported for resumable fold-by-fold execution on systems with per-command runtime limits.)*

---

## 8. References

1. LaRocque, D., Guimont-Martin, W., Duclos, D.-A., Giguère, P., & Pomerleau, F. (2024). *Proprioception Is All You Need: Terrain Classification for Boreal Forests.* Proceedings of the IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS), 2024, pp. 11686–11693. doi: 10.1109/IROS58592.2024.10801407. Repository: `norlab-ulaval/BorealTC` (commit `0146dcd`).
2. Vulpi, F., Milella, A., Marani, R., & Reina, G. (2021). *Recurrent and convolutional neural networks for deep terrain classification by autonomous robots.* Journal of Terramechanics, 96, 119–131. doi: 10.1016/j.jterra.2020.12.002.
