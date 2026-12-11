# BorealTC-Only 10-Run MVP Workspace

This folder holds the clean, fresh-start **Minimum Viable Product (MVP)** — a small, fast working prototype used to test every step of our terrain-classification pipeline before scaling up to the complete dataset.

Every number, table, manifest, and chart in this folder is measured directly from **`data/borealtc/`** by `mvp/audit_mvp_dataset.py` with zero external dataset dependencies.

---

## 1. Strict Data Scope: BorealTC Only

- **Dataset used:** **BorealTC** (`data/borealtc/`), collected with a Clearpath Husky A200 wheeled robot driving across five outdoor and indoor surfaces in Quebec City and Forêt Montmorency, Canada (*asphalt*, *flooring*, *ice*, *sandy loam*, and *snow*) (LaRocque et al., *IROS*, 2024).
- **What the robot senses (proprioception):** *Proprioception* means internal self-sensing — measuring what the robot feels inside its own body and wheels rather than looking outward with a camera or laser scanner. Each recording comes as two paired comma-separated value (CSV) tables:
  - **IMU (Inertial Measurement Unit — motion sensor, `imu_*.csv`):** 6 motion readings recorded **100 times per second (100 Hz)** — spinning speed along three axes (`wx`, `wy`, `wz`) and linear acceleration/bumps along three axes (`ax`, `ay`, `az`).
  - **PRO (wheel and motor sensors, `pro_*.csv`):** 4 drivetrain readings recorded **6.5 times per second (6.5 Hz)** — electrical current drawn by the left and right motors (`curL`, `curR`) and left/right wheel speeds (`velL`, `velR`).
- **Vulpi dataset excluded and actively blocked:** This workspace strictly uses **`data/borealtc/` only**. The separate Vulpi dataset (`data/vulpi/`) has been removed from `main`, and `mvp/mvp_config.py` includes an active safety check (`validate_borealtc_only_path`) that raises a `ValueError` if any path or folder ever references `vulpi`.
- **Why the `MIXED` recording is excluded from 5-class training:** Alongside the 71 single-surface ("pure") runs, `data/borealtc/` contains 1 multi-surface recording (`data/borealtc/MIXED/imu_00.csv` and `pro_00.csv`; `15,003,758` bytes = `14.31 MiB` / `15.00 MB`, `19.20 min`). In that file, **59.17%** of the motion-sensor rows (`67,997` of `114,924` rows) have no terrain label (`NaN`) because the robot was transitioning between surfaces (`ASPHALT`, `SNOW`, and `FLOORING`). Keeping it separate ensures our 5-class prototype only trains and evaluates on cleanly labeled single-surface data.

---

## 2. Plain-Language Key to Size and Clip Measurements

Because researchers measure sensor datasets in several ways, this audit reports every measurement transparently so there is no ambiguity:

- **Binary `MiB` vs. decimal `MB`:** Computers report file sizes using two slightly different units — **binary mebibytes (`MiB`)**, which divide raw bytes by `1,048,576` (`1024 × 1024`), and **decimal megabytes (`MB`)**, which divide raw bytes by `1,000,000`. Both are shown side by side alongside exact raw byte counts.
- **Aligned 100 Hz rows and duration:** Because the motion sensor runs fast (`100 Hz`, one reading every `10 ms`) and the wheel/motor sensor runs slower (`6.5 Hz`), aligning them puts both tables on the exact same `10 ms` clock (`100` rows per second) by holding each wheel/motor reading steady until the next reading arrives. Total aligned time is simply `aligned_100hz_rows / 100.0` seconds.
- **Sliding-window clips (`1.0 s` and `1.7 s`):** A *sliding window* chops a continuous recording into short, fixed-length snippets ("clips") by moving forward in fixed steps ("strides").
  - **Prior prototype format (`1.0 s` clips, `0.5 s` stride):** `100` aligned rows per clip, stepping forward by `50` rows (`0.5 s`).
  - **Direct `1.7 s` clips (`0.5 s` or `0.1 s` stride):** `170` aligned rows per clip, stepping directly across each aligned recording by `50` rows (`0.5 s`) or `10` rows (`0.1 s`).
- **5-second non-overlapping partitions & BorealTC `1.7 s` class-balanced ("homogeneous") clips:** In LaRocque et al. (*IROS*, 2024), each recording is first cut into separate **5-second blocks (`500` raw IMU rows)** that do not share any timestamps (discarding leftover trailing pieces shorter than 5 seconds). Putting whole 5-second blocks into either training or testing prevents overlapping fragments of the same few seconds from leaking across the split. Inside each 5-second block, a `1.7 s` (`170`-row) window can slide at most `33` times with a `0.1 s` (`10`-row) base step. **Homogeneous class balancing** automatically widens the step size on terrains that have more 5-second blocks so that **all 5 terrains produce nearly the same total number of `1.7 s` clips**.

> **Why `115.92 min` vs. `119.64 min`?** The original `data/borealtc/README.md` describes the dataset as "116 min." That number comes directly from the `1,391` complete 5-second blocks across the 71 pure runs (`1,391 × 5 s = 6,955 s = 115.92 min`). When you also include the short trailing ends (`< 5 s`) of all 71 runs, the raw motion-sensor span is `118.93 min`, the combined IMU+PRO span ("union duration") is `119.63 min`, and the 100 Hz aligned grid spans `119.64 min`. All four are recorded in `mvp/data_manifest.json`.

---

## 3. Confirmed 10 Prototype Runs (Exact Prior MVP Subset)

To maintain exact continuity with the prior prototype, this MVP uses **two compact runs per terrain matching the exact 10-run subset from the prior prototype** (defined once in `mvp/mvp_config.py` as `MVP_RUNS`):

| Terrain | Run ID | IMU Bytes | PRO Bytes | Total Bytes | Binary MiB | Decimal MB | Raw IMU Rows | Raw PRO Rows | Aligned 100 Hz Rows | Aligned Dur (s) | 1.0 s Clips (0.5 s step) | 1.7 s Direct (0.5 s / 0.1 s) | 5 s Blocks |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `asphalt` | `00` | 633,777 | 22,116 | 655,893 | 0.6255 | 0.6559 | 5,186 | 338 | 5,186 | 51.86 | 102 | 101 / 502 | 10 |
| `asphalt` | `02` | 115,169 | 4,247 | 119,416 | 0.1139 | 0.1194 | 950 | 65 | 985 | 9.85 | 18 | 17 / 82 | 1 |
| `flooring` | `01` | 241,559 | 8,530 | 250,089 | 0.2385 | 0.2501 | 1,979 | 131 | 2,001 | 20.01 | 39 | 37 / 184 | 3 |
| `flooring` | `02` | 306,471 | 11,101 | 317,572 | 0.3029 | 0.3176 | 2,507 | 166 | 2,539 | 25.39 | 49 | 48 / 237 | 5 |
| `ice` | `04` | 220,725 | 7,601 | 228,326 | 0.2177 | 0.2283 | 1,805 | 117 | 1,805 | 18.05 | 35 | 33 / 164 | 3 |
| `ice` | `07` | 227,291 | 8,154 | 235,445 | 0.2245 | 0.2354 | 1,867 | 125 | 1,908 | 19.08 | 37 | 35 / 174 | 3 |
| `sandy_loam` | `00` | 114,131 | 4,250 | 118,381 | 0.1129 | 0.1184 | 942 | 65 | 985 | 9.85 | 18 | 17 / 82 | 1 |
| `sandy_loam` | `09` | 259,119 | 9,312 | 268,431 | 0.2560 | 0.2684 | 2,138 | 143 | 2,185 | 21.85 | 42 | 41 / 202 | 4 |
| `snow` | `00` | 281,973 | 9,218 | 291,191 | 0.2777 | 0.2912 | 2,326 | 152 | 2,326 | 23.26 | 45 | 44 / 216 | 4 |
| `snow` | `04` | 267,500 | 9,603 | 277,103 | 0.2643 | 0.2771 | 2,197 | 142 | 2,197 | 21.97 | 42 | 41 / 203 | 4 |
| **Total** | **10 runs** | **2,667,715** | **94,132** | **2,761,847** | **2.6339** | **2.7618** | **21,897** | **1,444** | **22,117** | **221.17** | **427** | **414 / 2,046** | **38** |

---

## 4. MVP (10 Runs) vs. Full-Scale BorealTC (71 Pure Runs + 1 Excluded MIXED Run)

Every value below is computed directly from `data/borealtc/` and saved in `mvp/mvp_vs_full_comparison.csv` and `mvp/data_manifest.json`:

| Terrain | MVP Run IDs | MVP / Full Runs | MVP Disk (MiB / MB) | Full Disk (MiB / MB) | MVP / Full Aligned Dur | MVP / Full 100 Hz Rows | MVP / Full 1.0 s Clips | MVP / Full 1.7 s Direct (0.5 s) | MVP / Full 5 s Blocks | MVP / Full BorealTC 1.7 s Balanced Clips |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `asphalt` | `00, 02` | 2 / 7 | 0.74 / 0.78 | 6.88 / 7.22 | 61.71 s / 572.49 s | 6,171 / 57,249 | 120 / 1,135 | 118 / 1,125 | 11 / 111 | 165 / 3,663 |
| `flooring` | `01, 02` | 2 / 10 | 0.54 / 0.57 | 25.99 / 27.25 | 45.40 s / 2,147.15 s | 4,540 / 214,715 | 88 / 4,281 | 85 / 4,266 | 8 / 423 | 160 / 3,384 |
| `ice` | `04, 07` | 2 / 13 | 0.44 / 0.46 | 27.75 / 29.10 | 37.13 s / 2,302.48 s | 3,713 / 230,248 | 72 / 4,587 | 68 / 4,566 | 6 / 450 | 162 / 3,600 |
| `sandy_loam` | `00, 09` | 2 / 14 | 0.37 / 0.39 | 7.97 / 8.36 | 31.70 s / 671.05 s | 3,170 / 67,105 | 60 / 1,321 | 58 / 1,304 | 5 / 126 | 165 / 3,654 |
| `snow` | `00, 04` | 2 / 27 | 0.54 / 0.57 | 17.74 / 18.61 | 45.23 s / 1,484.98 s | 4,523 / 148,498 | 87 / 2,929 | 85 / 2,893 | 8 / 281 | 160 / 3,653 |
| **Total (5 Pure)** | **10 runs** | **10 / 71** | **2.63 / 2.76** | **86.34 / 90.53** | **3.69 m / 119.64 m** | **22,117 / 717,815** | **427 / 14,253** | **414 / 14,154** | **38 / 1,391** | **812 / 17,954** |
| **MVP Share (%)** | — | **14.08%** | **3.05%** | 100.00% | **3.08%** | **3.08%** | **3.00%** | **2.92%** | **2.73%** | **4.52%** |
| *`MIXED` (Excluded)* | *none* | *0 / 1* | *0.00 / 0.00* | *14.31 / 15.00* | *0.00 m / 19.20 m* | *0 / 115,185* | *0 / 2,302* | *0 / 2,301* | *0 / 229* | *excluded* |

![MVP vs. Full-Scale BorealTC Dataset Comparison](plots/mvp_vs_full_dataset_comparison.png)

### Key Takeaways From This Audit

1. **Roughly 3% of the raw data, 14% of the runs:** The 10 MVP runs represent **14.08%** of the pure recordings (`10` of `71`), but because they are compact runs, they account for only **3.05%** of disk space (`2.63 MiB` vs. `86.34 MiB`, or `2.76 MB` vs. `90.53 MB` decimal), **3.08%** of aligned recording time (`3.69 min` vs. `119.64 min`), and **3.00%** of `1.0 s` clips (`427` vs. `14,253`). This makes iteration ~20–30× faster while exercising all 5 terrains.
2. **Full 5-fold cross-validation works cleanly on the 10-run MVP:** *5-fold cross-validation* splits the non-overlapping 5-second blocks into 5 equal groups so every block gets tested once without overlapping training data. Because the smallest terrain in the 10-run MVP (`sandy_loam`) has **exactly `5` complete 5-second blocks** (`min_partitions = 5`), every single fold receives at least one clean 5-second block from every terrain (`1` block per fold for `sandy_loam`, up to `2–3` blocks per fold for `asphalt`). Applying BorealTC's class-balancing rule produces **`812` balanced `1.7 s` clips** (`160–165` per terrain) — **4.52%** of the full dataset's **`17,954`** balanced clips (`3,384–3,663` per terrain).
3. **Why BorealTC's class balancing matters:** In the unadjusted full dataset (`Panel B`), `ice` (`4,587` clips) and `flooring` (`4,281` clips) have nearly four times as many `1.0 s` clips as `asphalt` (`1,135` clips) and `sandy_loam` (`1,321` clips). BorealTC's per-terrain stride inside 5-second blocks (`Panel C`) evens out all five classes in both the 10-run MVP and full-scale training.

---

## 5. Folder Contents & How to Re-Verify Everything

| File | Purpose |
|---|---|
| `mvp/mvp_config.py` | Single source of truth for `data/borealtc/`, sensor channels, window/partition settings, the exact 10 `MVP_RUNS`, and the active `vulpi` exclusion guard. |
| `mvp/audit_mvp_dataset.py` | Standalone verification script (uses only Python stdlib + `numpy`, `pandas`, `matplotlib`) that measures every run directly from `data/borealtc/`, runs strict self-assertions, and regenerates the manifest, CSV, and plot. |
| `mvp/data_manifest.json` | Machine-readable JSON record of every run, per-terrain totals, BorealTC 1.7 s balancing parameters, and the `MIXED` label breakdown. |
| `mvp/mvp_vs_full_comparison.csv` | Clean 8-row tabular comparison (5 pure terrains, pure total, MVP share %, and excluded `MIXED` run). |
| `mvp/plots/mvp_vs_full_dataset_comparison.png` | 2×2 visual comparison of disk size, `1.0 s` clips, BorealTC `1.7 s` balanced clips, and overall MVP share. |

Run these commands from the repository root to re-verify syntax, safety guards, and every number from scratch:

```bash
python3 -m py_compile mvp/mvp_config.py mvp/audit_mvp_dataset.py
python3 mvp/mvp_config.py
python3 mvp/audit_mvp_dataset.py
```

---

## 6. Peer-Reviewed References

1. **LaRocque, D., Guimont-Martin, W., Duclos, D.-A., Giguère, P., & Pomerleau, F. (2024).** *Proprioception Is All You Need: Terrain Classification for Boreal Forests.* IEEE/RSJ International Conference on Intelligent Robots and Systems (IROS 2024) / arXiv:2403.16877. — Source of the BorealTC dataset, the 5-second non-overlapping partitioning scheme, and the class-balanced `1.7 s` 2D spectrogram CNN evaluation protocol.
2. **Vulpi, F., Milella, A., Marani, R., & Reina, G. (2021).** *Recurrent and convolutional neural networks for deep terrain classification by autonomous robots.* Journal of Terramechanics, 96, 119–131. — Cited strictly as methodological background for the 2D time-frequency image CNN design adopted by LaRocque et al. (2024); **Vulpi's dataset is NOT used in this workspace.**
