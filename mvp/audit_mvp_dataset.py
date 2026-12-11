"""Standalone deterministic audit of the BorealTC-only 10-run MVP vs. Full Scale.

Reads every CSV recording directly from ``data/borealtc/``, enforces the strict
BorealTC-only guard (blocking any Vulpi dataset reference), runs ground-truth
self-assertions, and generates:
  - ``mvp/data_manifest.json``
  - ``mvp/mvp_vs_full_comparison.csv``
  - ``mvp/plots/mvp_vs_full_dataset_comparison.png``

Dependencies: Python standard library + ``numpy``, ``pandas``, ``matplotlib``.
Does not import ``archive/`` or ``utils/``.
"""

from __future__ import annotations

import csv
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# Allow running either as `python3 mvp/audit_mvp_dataset.py` or `python3 -m mvp.audit_mvp_dataset`.
_THIS_DIR = Path(__file__).resolve().parent
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))

from mvp_config import (  # noqa: E402
    BOREALTC_BASE_STRIDE_STEPS,
    BOREALTC_DATA_DIR,
    BOREALTC_DIRECT_STRIDE_STEPS,
    BOREALTC_N_FOLDS,
    BOREALTC_PART_WINDOW_S,
    BOREALTC_PART_WINDOW_STEPS,
    BOREALTC_WINDOW_STEPS,
    CHANNELS,
    EXCLUDED_FOLDERS,
    IMU_CHANNELS,
    MVP_DIR,
    MVP_RUNS,
    PRIOR_STRIDE_STEPS,
    PRIOR_WINDOW_STEPS,
    PRO_CHANNELS,
    PURE_TERRAINS,
    REPO_ROOT,
    RESAMPLE_RULE,
    TARGET_HZ,
    resolve_terrain_dir,
    validate_borealtc_only_path,
    validate_mvp_runs,
)

BYTES_PER_MIB: float = float(1024 ** 2)
BYTES_PER_MB_DECIMAL: float = 1_000_000.0
RUN_ID_PATTERN = re.compile(r"^imu_(\d+)\.csv$")

MANIFEST_PATH: Path = MVP_DIR / "data_manifest.json"
COMPARISON_CSV_PATH: Path = MVP_DIR / "mvp_vs_full_comparison.csv"
PLOT_PATH: Path = MVP_DIR / "plots" / "mvp_vs_full_dataset_comparison.png"

CSV_COLUMNS: List[str] = [
    "terrain",
    "mvp_run_ids",
    "mvp_runs",
    "full_runs",
    "mvp_csv_files",
    "full_csv_files",
    "mvp_bytes",
    "full_bytes",
    "mvp_mib",
    "full_mib",
    "mvp_mb_decimal",
    "full_mb_decimal",
    "mvp_imu_rows",
    "full_imu_rows",
    "mvp_pro_rows",
    "full_pro_rows",
    "mvp_aligned_100hz_rows",
    "full_aligned_100hz_rows",
    "mvp_aligned_duration_s",
    "full_aligned_duration_s",
    "mvp_aligned_duration_min",
    "full_aligned_duration_min",
    "mvp_clips_1_0s",
    "full_clips_1_0s",
    "mvp_clips_1_7s_direct_0_5s",
    "full_clips_1_7s_direct_0_5s",
    "mvp_clips_1_7s_direct_0_1s",
    "full_clips_1_7s_direct_0_1s",
    "mvp_partitions_5s",
    "full_partitions_5s",
    "mvp_clips_1_7s_borealtc_homogeneous",
    "full_clips_1_7s_borealtc_homogeneous",
]


def count_sliding_windows(n_rows: int, window_steps: int, stride_steps: int) -> int:
    """Count complete sliding windows of length ``window_steps`` stepping by ``stride_steps``."""
    if n_rows < window_steps:
        return 0
    return len(range(0, n_rows - window_steps + 1, stride_steps))


def align_imu_and_pro_numeric(imu_df: pd.DataFrame, pro_df: pd.DataFrame) -> pd.DataFrame:
    """Align numeric IMU (100 Hz) and PRO (~6.5 Hz) signals onto one 100 Hz (10 ms) clock.

    Explicitly selects only numeric ``IMU_CHANNELS`` and ``PRO_CHANNELS`` before
    resampling so ``MIXED/*.csv`` (which contains a string ``terrain`` column)
    processes cleanly under pandas 3.x.
    """
    imu_num = imu_df[list(IMU_CHANNELS)].copy()
    pro_num = pro_df[list(PRO_CHANNELS)].copy()

    imu_num.index = pd.to_timedelta(imu_df["time"], unit="s")
    pro_num.index = pd.to_timedelta(pro_df["time"], unit="s")

    resampled_imu = imu_num.resample(RESAMPLE_RULE).mean().ffill().bfill()
    resampled_pro = pro_num.resample(RESAMPLE_RULE).mean().ffill().bfill()

    fused = pd.concat([resampled_imu, resampled_pro], axis=1).ffill().bfill()
    return fused[list(CHANNELS)]


def discover_runs_in_dir(terrain_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Return sorted ``(run_id, imu_csv, pro_csv)`` tuples inside ``terrain_dir``."""
    runs: List[Tuple[str, Path, Path]] = []
    for entry in sorted(terrain_dir.iterdir()):
        if not entry.is_file():
            continue
        match = RUN_ID_PATTERN.match(entry.name)
        if not match:
            continue
        run_id = match.group(1)
        pro_path = terrain_dir / f"pro_{run_id}.csv"
        if not pro_path.is_file():
            raise FileNotFoundError(
                f"Matched {entry.name} in {terrain_dir} without paired {pro_path.name}"
            )
        runs.append((run_id, entry, pro_path))
    return runs


def _extract_label_breakdown(df: pd.DataFrame) -> Dict[str, int] | None:
    """Summarize string ``terrain`` labels (including NaN unlabeled rows) if present."""
    if "terrain" not in df.columns:
        return None
    breakdown: Dict[str, int] = {"unlabeled_nan": int(df["terrain"].isna().sum())}
    counts = df["terrain"].dropna().value_counts()
    for label, count in counts.items():
        breakdown[str(label)] = int(count)
    return breakdown


def audit_single_run(
    terrain: str,
    run_id: str,
    imu_path: Path,
    pro_path: Path,
) -> Dict[str, Any]:
    """Measure disk size, raw counts, durations, 100 Hz alignment, and clip counts for one run."""
    imu_bytes = int(imu_path.stat().st_size)
    pro_bytes = int(pro_path.stat().st_size)
    total_bytes = imu_bytes + pro_bytes

    imu_df = pd.read_csv(imu_path)
    pro_df = pd.read_csv(pro_path)

    for col in ("time", *IMU_CHANNELS):
        if col not in imu_df.columns:
            raise ValueError(f"Expected column {col!r} missing from {imu_path}")
    for col in ("time", *PRO_CHANNELS):
        if col not in pro_df.columns:
            raise ValueError(f"Expected column {col!r} missing from {pro_path}")

    imu_rows = int(len(imu_df))
    pro_rows = int(len(pro_df))

    imu_dt_min = float(imu_df["time"].diff().dropna().min())
    pro_dt_min = float(pro_df["time"].diff().dropna().min())
    imu_freq_hz = round(1.0 / imu_dt_min, 1)
    pro_freq_hz = round(1.0 / pro_dt_min, 1)

    t_imu_start = float(imu_df["time"].iloc[0])
    t_imu_end = float(imu_df["time"].iloc[-1])
    t_pro_start = float(pro_df["time"].iloc[0])
    t_pro_end = float(pro_df["time"].iloc[-1])

    imu_duration_s = t_imu_end - t_imu_start
    pro_duration_s = t_pro_end - t_pro_start
    union_duration_s = max(t_imu_end, t_pro_end) - min(t_imu_start, t_pro_start)

    fused_100hz = align_imu_and_pro_numeric(imu_df, pro_df)
    aligned_100hz_rows = int(len(fused_100hz))
    aligned_duration_s = aligned_100hz_rows / float(TARGET_HZ)

    clips_1_0s = count_sliding_windows(
        aligned_100hz_rows, PRIOR_WINDOW_STEPS, PRIOR_STRIDE_STEPS
    )
    clips_1_7s_direct_0_5s = count_sliding_windows(
        aligned_100hz_rows, BOREALTC_WINDOW_STEPS, BOREALTC_DIRECT_STRIDE_STEPS
    )
    clips_1_7s_direct_0_1s = count_sliding_windows(
        aligned_100hz_rows, BOREALTC_WINDOW_STEPS, BOREALTC_BASE_STRIDE_STEPS
    )
    partitions_5s = imu_rows // BOREALTC_PART_WINDOW_STEPS

    record: Dict[str, Any] = {
        "terrain": terrain,
        "run_id": run_id,
        "imu_file": str(imu_path.relative_to(REPO_ROOT)),
        "pro_file": str(pro_path.relative_to(REPO_ROOT)),
        "imu_bytes": imu_bytes,
        "pro_bytes": pro_bytes,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / BYTES_PER_MIB, 6),
        "total_mb_decimal": round(total_bytes / BYTES_PER_MB_DECIMAL, 6),
        "imu_rows": imu_rows,
        "pro_rows": pro_rows,
        "imu_freq_hz": imu_freq_hz,
        "pro_freq_hz": pro_freq_hz,
        "imu_duration_s": round(imu_duration_s, 4),
        "pro_duration_s": round(pro_duration_s, 4),
        "union_duration_s": round(union_duration_s, 4),
        "aligned_100hz_rows": aligned_100hz_rows,
        "aligned_duration_s": round(aligned_duration_s, 4),
        "clips_1_0s_stride_0_5s": clips_1_0s,
        "clips_1_7s_direct_stride_0_5s": clips_1_7s_direct_0_5s,
        "clips_1_7s_direct_stride_0_1s": clips_1_7s_direct_0_1s,
        "partitions_5s": partitions_5s,
    }

    imu_labels = _extract_label_breakdown(imu_df)
    if imu_labels is not None:
        record["imu_label_breakdown"] = imu_labels
        record["pro_label_breakdown"] = _extract_label_breakdown(pro_df)

    return record


def compute_borealtc_partition_clips(
    partitions_by_terrain: Dict[str, int],
) -> Dict[str, Any]:
    """Compute exact BorealTC 1.7 s homogeneous and non-homogeneous clip counts.

    Replicates the exact integer math from LaRocque et al. (IROS 2024)
    (``PW_len=500, MW_len=170, ST_len=10 -> n_strides_part=33``) without
    importing ``utils/preprocessing.py``.
    """
    pw_len = BOREALTC_PART_WINDOW_STEPS
    mw_len = BOREALTC_WINDOW_STEPS
    st_len = BOREALTC_BASE_STRIDE_STEPS
    n_strides_part = (pw_len - mw_len) // st_len  # (500 - 170) // 10 = 33

    min_partitions = min(partitions_by_terrain.values())
    strides_min = n_strides_part * min_partitions

    per_terrain: Dict[str, Dict[str, Any]] = {}
    total_hom = 0
    total_non_hom = 0

    for terrain in PURE_TERRAINS:
        p_c = int(partitions_by_terrain[terrain])
        n_slides_c = int(strides_min / p_c)
        aug_stride_steps_c = (pw_len - mw_len) // n_slides_c
        effective_stride_s_c = round(aug_stride_steps_c / float(TARGET_HZ), 4)
        hom_clips_c = p_c * n_slides_c
        non_hom_clips_c = p_c * n_strides_part

        per_terrain[terrain] = {
            "partitions_5s": p_c,
            "n_slides_per_partition": n_slides_c,
            "aug_stride_steps": aug_stride_steps_c,
            "effective_stride_s": effective_stride_s_c,
            "homogeneous_clips": hom_clips_c,
            "non_homogeneous_clips": non_hom_clips_c,
        }
        total_hom += hom_clips_c
        total_non_hom += non_hom_clips_c

    return {
        "pw_len_steps": pw_len,
        "mw_len_steps": mw_len,
        "base_stride_steps": st_len,
        "n_strides_per_partition_max": n_strides_part,
        "min_partitions_5s": min_partitions,
        "five_fold_cv_feasible": min_partitions >= BOREALTC_N_FOLDS,
        "target_clips_per_class": strides_min,
        "per_terrain": per_terrain,
        "total_homogeneous_clips": total_hom,
        "total_non_homogeneous_clips": total_non_hom,
    }


def aggregate_runs(
    runs: List[Dict[str, Any]],
    hom_clips: int | None = None,
    non_hom_clips: int | None = None,
    n_slides_per_partition: int | None = None,
    effective_stride_s: float | None = None,
) -> Dict[str, Any]:
    """Sum exact per-run measurements into a terrain or dataset total dictionary."""
    imu_bytes = sum(r["imu_bytes"] for r in runs)
    pro_bytes = sum(r["pro_bytes"] for r in runs)
    total_bytes = sum(r["total_bytes"] for r in runs)
    imu_rows = sum(r["imu_rows"] for r in runs)
    pro_rows = sum(r["pro_rows"] for r in runs)
    imu_duration_s = sum(r["imu_duration_s"] for r in runs)
    pro_duration_s = sum(r["pro_duration_s"] for r in runs)
    union_duration_s = sum(r["union_duration_s"] for r in runs)
    aligned_100hz_rows = sum(r["aligned_100hz_rows"] for r in runs)
    aligned_duration_s = aligned_100hz_rows / float(TARGET_HZ)
    clips_1_0s = sum(r["clips_1_0s_stride_0_5s"] for r in runs)
    clips_1_7s_0_5s = sum(r["clips_1_7s_direct_stride_0_5s"] for r in runs)
    clips_1_7s_0_1s = sum(r["clips_1_7s_direct_stride_0_1s"] for r in runs)
    partitions_5s = sum(r["partitions_5s"] for r in runs)

    summary: Dict[str, Any] = {
        "runs": len(runs),
        "csv_files": len(runs) * 2,
        "imu_bytes": imu_bytes,
        "pro_bytes": pro_bytes,
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / BYTES_PER_MIB, 6),
        "total_mb_decimal": round(total_bytes / BYTES_PER_MB_DECIMAL, 6),
        "imu_rows": imu_rows,
        "pro_rows": pro_rows,
        "imu_duration_s": round(imu_duration_s, 4),
        "imu_duration_min": round(imu_duration_s / 60.0, 4),
        "pro_duration_s": round(pro_duration_s, 4),
        "pro_duration_min": round(pro_duration_s / 60.0, 4),
        "union_duration_s": round(union_duration_s, 4),
        "union_duration_min": round(union_duration_s / 60.0, 4),
        "aligned_100hz_rows": aligned_100hz_rows,
        "aligned_duration_s": round(aligned_duration_s, 4),
        "aligned_duration_min": round(aligned_duration_s / 60.0, 4),
        "clips_1_0s_stride_0_5s": clips_1_0s,
        "clips_1_7s_direct_stride_0_5s": clips_1_7s_0_5s,
        "clips_1_7s_direct_stride_0_1s": clips_1_7s_0_1s,
        "partitions_5s": partitions_5s,
        "partitions_5s_duration_s": round(partitions_5s * BOREALTC_PART_WINDOW_S, 4),
        "partitions_5s_duration_min": round((partitions_5s * BOREALTC_PART_WINDOW_S) / 60.0, 4),
    }
    if hom_clips is not None:
        summary["borealtc_1_7s_homogeneous_clips"] = hom_clips
    if non_hom_clips is not None:
        summary["borealtc_1_7s_non_homogeneous_clips"] = non_hom_clips
    if n_slides_per_partition is not None:
        summary["borealtc_n_slides_per_partition"] = n_slides_per_partition
    if effective_stride_s is not None:
        summary["borealtc_effective_stride_s"] = effective_stride_s
    return summary


def compute_share_pct(mvp_agg: Dict[str, Any], full_agg: Dict[str, Any]) -> Dict[str, float]:
    """Compute MVP percentage share of Full-Scale Pure for every comparable metric."""
    metric_keys = [
        "runs",
        "csv_files",
        "total_bytes",
        "imu_rows",
        "pro_rows",
        "imu_duration_s",
        "union_duration_s",
        "aligned_100hz_rows",
        "aligned_duration_s",
        "clips_1_0s_stride_0_5s",
        "clips_1_7s_direct_stride_0_5s",
        "clips_1_7s_direct_stride_0_1s",
        "partitions_5s",
        "borealtc_1_7s_homogeneous_clips",
        "borealtc_1_7s_non_homogeneous_clips",
    ]
    shares: Dict[str, float] = {}
    for key in metric_keys:
        full_val = full_agg[key]
        mvp_val = mvp_agg[key]
        shares[key] = round((100.0 * float(mvp_val) / float(full_val)), 4) if full_val else 0.0
    return shares


def run_strict_assertions(
    total_files_in_borealtc: int,
    mvp_totals: Dict[str, Any],
    full_totals: Dict[str, Any],
    mixed_totals: Dict[str, Any],
    per_terrain_comp: Dict[str, Dict[str, Any]],
) -> None:
    """Verify BorealTC-only guard and all exact measured ground-truth counts."""
    # 1. Explicit Vulpi guard check
    try:
        validate_borealtc_only_path("data/vulpi")
    except ValueError:
        pass
    else:
        raise AssertionError("validate_borealtc_only_path('data/vulpi') did not raise ValueError")
    assert not (REPO_ROOT / "data" / "vulpi").exists(), "data/vulpi must not exist on disk"

    # 2. Total file count inside data/borealtc/
    assert total_files_in_borealtc == 146, (
        f"Expected 146 files in data/borealtc/, found {total_files_in_borealtc}"
    )

    # 3. MVP (10 runs) totals & per-terrain checks
    assert mvp_totals["runs"] == 10
    assert mvp_totals["csv_files"] == 20
    assert mvp_totals["total_bytes"] == 2_761_847
    assert round(mvp_totals["total_mib"], 2) == 2.63
    assert round(mvp_totals["total_mb_decimal"], 2) == 2.76
    assert mvp_totals["imu_rows"] == 21_897
    assert mvp_totals["pro_rows"] == 1_444
    assert mvp_totals["aligned_100hz_rows"] == 22_117
    assert round(mvp_totals["aligned_duration_s"] / 60.0, 2) == 3.69
    assert mvp_totals["clips_1_0s_stride_0_5s"] == 427
    assert mvp_totals["clips_1_7s_direct_stride_0_5s"] == 414
    assert mvp_totals["clips_1_7s_direct_stride_0_1s"] == 2_046
    assert mvp_totals["partitions_5s"] == 38
    assert mvp_totals["borealtc_1_7s_homogeneous_clips"] == 812
    assert mvp_totals["borealtc_1_7s_non_homogeneous_clips"] == 1_254

    expected_mvp_1s = {"asphalt": 120, "flooring": 88, "ice": 72, "sandy_loam": 60, "snow": 87}
    actual_mvp_1s = {
        t: per_terrain_comp[t]["mvp"]["clips_1_0s_stride_0_5s"] for t in PURE_TERRAINS
    }
    assert actual_mvp_1s == expected_mvp_1s, f"MVP 1.0 s mismatch: {actual_mvp_1s}"

    expected_mvp_hom = {"asphalt": 165, "flooring": 160, "ice": 162, "sandy_loam": 165, "snow": 160}
    actual_mvp_hom = {
        t: per_terrain_comp[t]["mvp"]["borealtc_1_7s_homogeneous_clips"] for t in PURE_TERRAINS
    }
    assert actual_mvp_hom == expected_mvp_hom, f"MVP 1.7 s hom mismatch: {actual_mvp_hom}"

    # 4. Full-Scale Pure (71 runs) totals & verified ground-truth per-terrain checks
    assert full_totals["runs"] == 71
    assert full_totals["csv_files"] == 142
    expected_full_runs = {"asphalt": 7, "flooring": 10, "ice": 13, "sandy_loam": 14, "snow": 27}
    actual_full_runs = {t: per_terrain_comp[t]["full_scale"]["runs"] for t in PURE_TERRAINS}
    assert actual_full_runs == expected_full_runs, f"Full runs mismatch: {actual_full_runs}"

    assert full_totals["total_bytes"] == 90_533_443
    assert round(full_totals["total_mib"], 2) == 86.34
    assert round(full_totals["total_mb_decimal"], 2) == 90.53
    assert full_totals["imu_rows"] == 713_634
    assert full_totals["pro_rows"] == 46_663
    assert full_totals["aligned_100hz_rows"] == 717_815
    assert round(full_totals["union_duration_s"] / 60.0, 2) == 119.63
    assert round(full_totals["aligned_duration_s"] / 60.0, 2) == 119.64
    assert full_totals["clips_1_0s_stride_0_5s"] == 14_253

    expected_full_1s = {
        "asphalt": 1_135,
        "flooring": 4_281,
        "ice": 4_587,
        "sandy_loam": 1_321,
        "snow": 2_929,
    }
    actual_full_1s = {
        t: per_terrain_comp[t]["full_scale"]["clips_1_0s_stride_0_5s"] for t in PURE_TERRAINS
    }
    assert actual_full_1s == expected_full_1s, f"Full 1.0 s mismatch: {actual_full_1s}"

    assert full_totals["clips_1_7s_direct_stride_0_5s"] == 14_154
    assert full_totals["clips_1_7s_direct_stride_0_1s"] == 70_615
    assert full_totals["partitions_5s"] == 1_391
    assert round(full_totals["partitions_5s_duration_min"], 2) == 115.92
    assert full_totals["borealtc_1_7s_homogeneous_clips"] == 17_954
    assert full_totals["borealtc_1_7s_non_homogeneous_clips"] == 45_903

    expected_full_hom = {
        "asphalt": 3_663,
        "flooring": 3_384,
        "ice": 3_600,
        "sandy_loam": 3_654,
        "snow": 3_653,
    }
    actual_full_hom = {
        t: per_terrain_comp[t]["full_scale"]["borealtc_1_7s_homogeneous_clips"]
        for t in PURE_TERRAINS
    }
    assert actual_full_hom == expected_full_hom, f"Full 1.7 s hom mismatch: {actual_full_hom}"

    # 5. MIXED (1 run, excluded) checks
    assert mixed_totals["runs"] == 1
    assert mixed_totals["csv_files"] == 2
    assert mixed_totals["total_bytes"] == 15_003_758
    assert round(mixed_totals["total_mib"], 2) == 14.31
    assert round(mixed_totals["total_mb_decimal"], 2) == 15.00
    assert mixed_totals["imu_rows"] == 114_924
    assert mixed_totals["pro_rows"] == 7_488
    assert mixed_totals["aligned_100hz_rows"] == 115_185
    assert mixed_totals["clips_1_0s_stride_0_5s"] == 2_302
    assert mixed_totals["partitions_5s"] == 229


def write_comparison_csv(
    per_terrain_comp: Dict[str, Dict[str, Any]],
    mvp_totals: Dict[str, Any],
    full_totals: Dict[str, Any],
    share_totals: Dict[str, float],
    mixed_totals: Dict[str, Any],
) -> None:
    """Write ``mvp/mvp_vs_full_comparison.csv`` with 8 explicit comparison rows."""
    rows: List[Dict[str, Any]] = []

    for terrain in PURE_TERRAINS:
        mvp_t = per_terrain_comp[terrain]["mvp"]
        full_t = per_terrain_comp[terrain]["full_scale"]
        rows.append(
            {
                "terrain": terrain,
                "mvp_run_ids": ",".join(MVP_RUNS[terrain]),
                "mvp_runs": mvp_t["runs"],
                "full_runs": full_t["runs"],
                "mvp_csv_files": mvp_t["csv_files"],
                "full_csv_files": full_t["csv_files"],
                "mvp_bytes": mvp_t["total_bytes"],
                "full_bytes": full_t["total_bytes"],
                "mvp_mib": f"{mvp_t['total_mib']:.4f}",
                "full_mib": f"{full_t['total_mib']:.4f}",
                "mvp_mb_decimal": f"{mvp_t['total_mb_decimal']:.4f}",
                "full_mb_decimal": f"{full_t['total_mb_decimal']:.4f}",
                "mvp_imu_rows": mvp_t["imu_rows"],
                "full_imu_rows": full_t["imu_rows"],
                "mvp_pro_rows": mvp_t["pro_rows"],
                "full_pro_rows": full_t["pro_rows"],
                "mvp_aligned_100hz_rows": mvp_t["aligned_100hz_rows"],
                "full_aligned_100hz_rows": full_t["aligned_100hz_rows"],
                "mvp_aligned_duration_s": f"{mvp_t['aligned_duration_s']:.2f}",
                "full_aligned_duration_s": f"{full_t['aligned_duration_s']:.2f}",
                "mvp_aligned_duration_min": f"{mvp_t['aligned_duration_min']:.4f}",
                "full_aligned_duration_min": f"{full_t['aligned_duration_min']:.4f}",
                "mvp_clips_1_0s": mvp_t["clips_1_0s_stride_0_5s"],
                "full_clips_1_0s": full_t["clips_1_0s_stride_0_5s"],
                "mvp_clips_1_7s_direct_0_5s": mvp_t["clips_1_7s_direct_stride_0_5s"],
                "full_clips_1_7s_direct_0_5s": full_t["clips_1_7s_direct_stride_0_5s"],
                "mvp_clips_1_7s_direct_0_1s": mvp_t["clips_1_7s_direct_stride_0_1s"],
                "full_clips_1_7s_direct_0_1s": full_t["clips_1_7s_direct_stride_0_1s"],
                "mvp_partitions_5s": mvp_t["partitions_5s"],
                "full_partitions_5s": full_t["partitions_5s"],
                "mvp_clips_1_7s_borealtc_homogeneous": mvp_t["borealtc_1_7s_homogeneous_clips"],
                "full_clips_1_7s_borealtc_homogeneous": full_t["borealtc_1_7s_homogeneous_clips"],
            }
        )

    rows.append(
        {
            "terrain": "TOTAL_PURE_5_TERRAINS",
            "mvp_run_ids": "10_runs_total",
            "mvp_runs": mvp_totals["runs"],
            "full_runs": full_totals["runs"],
            "mvp_csv_files": mvp_totals["csv_files"],
            "full_csv_files": full_totals["csv_files"],
            "mvp_bytes": mvp_totals["total_bytes"],
            "full_bytes": full_totals["total_bytes"],
            "mvp_mib": f"{mvp_totals['total_mib']:.4f}",
            "full_mib": f"{full_totals['total_mib']:.4f}",
            "mvp_mb_decimal": f"{mvp_totals['total_mb_decimal']:.4f}",
            "full_mb_decimal": f"{full_totals['total_mb_decimal']:.4f}",
            "mvp_imu_rows": mvp_totals["imu_rows"],
            "full_imu_rows": full_totals["imu_rows"],
            "mvp_pro_rows": mvp_totals["pro_rows"],
            "full_pro_rows": full_totals["pro_rows"],
            "mvp_aligned_100hz_rows": mvp_totals["aligned_100hz_rows"],
            "full_aligned_100hz_rows": full_totals["aligned_100hz_rows"],
            "mvp_aligned_duration_s": f"{mvp_totals['aligned_duration_s']:.2f}",
            "full_aligned_duration_s": f"{full_totals['aligned_duration_s']:.2f}",
            "mvp_aligned_duration_min": f"{mvp_totals['aligned_duration_min']:.4f}",
            "full_aligned_duration_min": f"{full_totals['aligned_duration_min']:.4f}",
            "mvp_clips_1_0s": mvp_totals["clips_1_0s_stride_0_5s"],
            "full_clips_1_0s": full_totals["clips_1_0s_stride_0_5s"],
            "mvp_clips_1_7s_direct_0_5s": mvp_totals["clips_1_7s_direct_stride_0_5s"],
            "full_clips_1_7s_direct_0_5s": full_totals["clips_1_7s_direct_stride_0_5s"],
            "mvp_clips_1_7s_direct_0_1s": mvp_totals["clips_1_7s_direct_stride_0_1s"],
            "full_clips_1_7s_direct_0_1s": full_totals["clips_1_7s_direct_stride_0_1s"],
            "mvp_partitions_5s": mvp_totals["partitions_5s"],
            "full_partitions_5s": full_totals["partitions_5s"],
            "mvp_clips_1_7s_borealtc_homogeneous": mvp_totals["borealtc_1_7s_homogeneous_clips"],
            "full_clips_1_7s_borealtc_homogeneous": full_totals["borealtc_1_7s_homogeneous_clips"],
        }
    )

    rows.append(
        {
            "terrain": "MVP_SHARE_PCT",
            "mvp_run_ids": "pct_of_full_pure",
            "mvp_runs": f"{share_totals['runs']:.2f}",
            "full_runs": "100.00",
            "mvp_csv_files": f"{share_totals['csv_files']:.2f}",
            "full_csv_files": "100.00",
            "mvp_bytes": f"{share_totals['total_bytes']:.2f}",
            "full_bytes": "100.00",
            "mvp_mib": f"{share_totals['total_bytes']:.2f}",
            "full_mib": "100.00",
            "mvp_mb_decimal": f"{share_totals['total_bytes']:.2f}",
            "full_mb_decimal": "100.00",
            "mvp_imu_rows": f"{share_totals['imu_rows']:.2f}",
            "full_imu_rows": "100.00",
            "mvp_pro_rows": f"{share_totals['pro_rows']:.2f}",
            "full_pro_rows": "100.00",
            "mvp_aligned_100hz_rows": f"{share_totals['aligned_100hz_rows']:.2f}",
            "full_aligned_100hz_rows": "100.00",
            "mvp_aligned_duration_s": f"{share_totals['aligned_duration_s']:.2f}",
            "full_aligned_duration_s": "100.00",
            "mvp_aligned_duration_min": f"{share_totals['aligned_duration_s']:.2f}",
            "full_aligned_duration_min": "100.00",
            "mvp_clips_1_0s": f"{share_totals['clips_1_0s_stride_0_5s']:.2f}",
            "full_clips_1_0s": "100.00",
            "mvp_clips_1_7s_direct_0_5s": f"{share_totals['clips_1_7s_direct_stride_0_5s']:.2f}",
            "full_clips_1_7s_direct_0_5s": "100.00",
            "mvp_clips_1_7s_direct_0_1s": f"{share_totals['clips_1_7s_direct_stride_0_1s']:.2f}",
            "full_clips_1_7s_direct_0_1s": "100.00",
            "mvp_partitions_5s": f"{share_totals['partitions_5s']:.2f}",
            "full_partitions_5s": "100.00",
            "mvp_clips_1_7s_borealtc_homogeneous": (
                f"{share_totals['borealtc_1_7s_homogeneous_clips']:.2f}"
            ),
            "full_clips_1_7s_borealtc_homogeneous": "100.00",
        }
    )

    rows.append(
        {
            "terrain": "MIXED_EXCLUDED",
            "mvp_run_ids": "excluded",
            "mvp_runs": 0,
            "full_runs": mixed_totals["runs"],
            "mvp_csv_files": 0,
            "full_csv_files": mixed_totals["csv_files"],
            "mvp_bytes": 0,
            "full_bytes": mixed_totals["total_bytes"],
            "mvp_mib": "0.0000",
            "full_mib": f"{mixed_totals['total_mib']:.4f}",
            "mvp_mb_decimal": "0.0000",
            "full_mb_decimal": f"{mixed_totals['total_mb_decimal']:.4f}",
            "mvp_imu_rows": 0,
            "full_imu_rows": mixed_totals["imu_rows"],
            "mvp_pro_rows": 0,
            "full_pro_rows": mixed_totals["pro_rows"],
            "mvp_aligned_100hz_rows": 0,
            "full_aligned_100hz_rows": mixed_totals["aligned_100hz_rows"],
            "mvp_aligned_duration_s": "0.00",
            "full_aligned_duration_s": f"{mixed_totals['aligned_duration_s']:.2f}",
            "mvp_aligned_duration_min": "0.0000",
            "full_aligned_duration_min": f"{mixed_totals['aligned_duration_min']:.4f}",
            "mvp_clips_1_0s": 0,
            "full_clips_1_0s": mixed_totals["clips_1_0s_stride_0_5s"],
            "mvp_clips_1_7s_direct_0_5s": 0,
            "full_clips_1_7s_direct_0_5s": mixed_totals["clips_1_7s_direct_stride_0_5s"],
            "mvp_clips_1_7s_direct_0_1s": 0,
            "full_clips_1_7s_direct_0_1s": mixed_totals["clips_1_7s_direct_stride_0_1s"],
            "mvp_partitions_5s": 0,
            "full_partitions_5s": mixed_totals["partitions_5s"],
            "mvp_clips_1_7s_borealtc_homogeneous": 0,
            "full_clips_1_7s_borealtc_homogeneous": "excluded",
        }
    )

    COMPARISON_CSV_PATH.parent.mkdir(parents=True, exist_ok=True)
    with COMPARISON_CSV_PATH.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def generate_comparison_plot(
    per_terrain_comp: Dict[str, Dict[str, Any]],
    mvp_totals: Dict[str, Any],
    full_totals: Dict[str, Any],
    share_totals: Dict[str, float],
    mixed_totals: Dict[str, Any],
) -> None:
    """Create a publication-quality 2x2 comparison chart with zero overlapping labels."""
    PLOT_PATH.parent.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
        }
    )

    # Okabe-Ito colorblind-safe palette
    color_full = "#0072B2"  # Blue
    color_mvp = "#E69F00"   # Amber / Orange
    color_share = "#009E73"  # Bluish green

    terrain_labels = ["Asphalt", "Flooring", "Ice", "Sandy\nLoam", "Snow"]
    x = np.arange(len(PURE_TERRAINS))
    bar_width = 0.37

    mvp_mib = [per_terrain_comp[t]["mvp"]["total_mib"] for t in PURE_TERRAINS]
    full_mib = [per_terrain_comp[t]["full_scale"]["total_mib"] for t in PURE_TERRAINS]

    mvp_1s = [per_terrain_comp[t]["mvp"]["clips_1_0s_stride_0_5s"] for t in PURE_TERRAINS]
    full_1s = [per_terrain_comp[t]["full_scale"]["clips_1_0s_stride_0_5s"] for t in PURE_TERRAINS]

    mvp_hom = [
        per_terrain_comp[t]["mvp"]["borealtc_1_7s_homogeneous_clips"] for t in PURE_TERRAINS
    ]
    full_hom = [
        per_terrain_comp[t]["full_scale"]["borealtc_1_7s_homogeneous_clips"] for t in PURE_TERRAINS
    ]

    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.6), dpi=200)
    fig.patch.set_facecolor("white")

    def _style_grouped_log_panel(
        ax: plt.Axes,
        mvp_vals: List[float],
        full_vals: List[float],
        title: str,
        ylabel: str,
        fmt_fn,
        y_min: float,
        y_max: float,
        legend_mvp: str,
        legend_full: str,
    ) -> None:
        bars_mvp = ax.bar(
            x - bar_width / 2,
            mvp_vals,
            width=bar_width,
            color=color_mvp,
            edgecolor="#333333",
            linewidth=0.6,
            label=legend_mvp,
            zorder=3,
        )
        bars_full = ax.bar(
            x + bar_width / 2,
            full_vals,
            width=bar_width,
            color=color_full,
            edgecolor="#333333",
            linewidth=0.6,
            label=legend_full,
            zorder=3,
        )
        ax.set_yscale("log")
        ax.set_ylim(y_min, y_max)
        ax.set_xticks(x)
        ax.set_xticklabels(terrain_labels)
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=10)
        ax.grid(axis="y", linestyle="--", alpha=0.35, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#CCCCCC")

        for bar in bars_mvp:
            h = bar.get_height()
            ax.annotate(
                fmt_fn(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#8A5600",
            )
        for bar in bars_full:
            h = bar.get_height()
            ax.annotate(
                fmt_fn(h),
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 4),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8.8,
                fontweight="bold",
                color="#004C78",
            )

    # Panel A: Disk Size (MiB)
    _style_grouped_log_panel(
        ax=axes[0, 0],
        mvp_vals=mvp_mib,
        full_vals=full_mib,
        title="A. Disk Size per Terrain (Binary MiB, Log Scale)",
        ylabel="Disk Size (MiB, 1 MiB = 1,048,576 B)",
        fmt_fn=lambda v: f"{v:.2f}",
        y_min=0.1,
        y_max=110.0,
        legend_mvp=f"MVP (10 runs: {mvp_totals['total_mib']:.2f} MiB)",
        legend_full=f"Full Pure (71 runs: {full_totals['total_mib']:.2f} MiB)",
    )

    # Panel B: 1.0 s Sliding-Window Clips (Prior MVP format)
    _style_grouped_log_panel(
        ax=axes[0, 1],
        mvp_vals=mvp_1s,
        full_vals=full_1s,
        title="B. 1.0 s Sliding-Window Clips (0.5 s Step, Log Scale)",
        ylabel="Number of 1.0 s Clips",
        fmt_fn=lambda v: f"{int(round(v)):,}",
        y_min=20.0,
        y_max=22_000.0,
        legend_mvp=f"MVP (total: {mvp_totals['clips_1_0s_stride_0_5s']:,} clips)",
        legend_full=f"Full Pure (total: {full_totals['clips_1_0s_stride_0_5s']:,} clips)",
    )

    # Panel C: BorealTC 1.7 s Homogeneous Clips
    _style_grouped_log_panel(
        ax=axes[1, 0],
        mvp_vals=mvp_hom,
        full_vals=full_hom,
        title="C. BorealTC 1.7 s Class-Balanced Clips (5 s Partitions, Log Scale)",
        ylabel="Number of 1.7 s Balanced Clips",
        fmt_fn=lambda v: f"{int(round(v)):,}",
        y_min=40.0,
        y_max=18_000.0,
        legend_mvp=f"MVP (total: {mvp_totals['borealtc_1_7s_homogeneous_clips']:,} clips)",
        legend_full=f"Full Pure (total: {full_totals['borealtc_1_7s_homogeneous_clips']:,} clips)",
    )

    # Panel D: Horizontal Summary Bar Chart of MVP Share (%)
    ax_d = axes[1, 1]
    share_items = [
        (
            "5 s Non-Overlapping\nPartitions",
            share_totals["partitions_5s"],
            f"{share_totals['partitions_5s']:.2f}%  ({mvp_totals['partitions_5s']} / {full_totals['partitions_5s']:,})",
        ),
        (
            "1.0 s Clips\n(0.5 s step)",
            share_totals["clips_1_0s_stride_0_5s"],
            f"{share_totals['clips_1_0s_stride_0_5s']:.2f}%  ({mvp_totals['clips_1_0s_stride_0_5s']:,} / {full_totals['clips_1_0s_stride_0_5s']:,})",
        ),
        (
            "Disk Size\n(CSV bytes)",
            share_totals["total_bytes"],
            f"{share_totals['total_bytes']:.2f}%  ({mvp_totals['total_mib']:.2f} / {full_totals['total_mib']:.2f} MiB)",
        ),
        (
            "Aligned Time &\n100 Hz Rows",
            share_totals["aligned_100hz_rows"],
            f"{share_totals['aligned_100hz_rows']:.2f}%  ({mvp_totals['aligned_duration_min']:.2f} / {full_totals['aligned_duration_min']:.2f} min)",
        ),
        (
            "BorealTC 1.7 s\nBalanced Clips",
            share_totals["borealtc_1_7s_homogeneous_clips"],
            f"{share_totals['borealtc_1_7s_homogeneous_clips']:.2f}%  ({mvp_totals['borealtc_1_7s_homogeneous_clips']:,} / {full_totals['borealtc_1_7s_homogeneous_clips']:,})",
        ),
        (
            "Recording Runs\n(IMU + PRO pairs)",
            share_totals["runs"],
            f"{share_totals['runs']:.2f}%  ({mvp_totals['runs']} / {full_totals['runs']} runs)",
        ),
    ]

    y_pos = np.arange(len(share_items))
    y_labels = [item[0] for item in share_items]
    pct_values = [item[1] for item in share_items]
    annotations = [item[2] for item in share_items]

    h_bars = ax_d.barh(
        y_pos,
        pct_values,
        height=0.58,
        color=color_share,
        edgecolor="#333333",
        linewidth=0.6,
        zorder=3,
    )
    ax_d.set_yticks(y_pos)
    ax_d.set_yticklabels(y_labels)
    ax_d.set_xlim(0, 26.0)
    ax_d.set_xlabel("MVP Share of Full-Scale Pure BorealTC (%)")
    ax_d.set_title("D. Overall MVP Footprint vs. Full-Scale Pure BorealTC", pad=10)
    ax_d.grid(axis="x", linestyle="--", alpha=0.35, zorder=0)
    ax_d.spines["top"].set_visible(False)
    ax_d.spines["right"].set_visible(False)

    for bar, text in zip(h_bars, annotations):
        w = bar.get_width()
        ax_d.annotate(
            text,
            xy=(w, bar.get_y() + bar.get_height() / 2),
            xytext=(6, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=9.0,
            fontweight="bold",
            color="#00523B",
        )

    fig.suptitle(
        "BorealTC-Only Dataset Audit: 10-Run MVP Prototype vs. Full-Scale Pure Dataset (71 Runs)",
        fontsize=14,
        fontweight="bold",
        y=0.97,
    )
    fig.text(
        0.5,
        0.015,
        (
            "Source: data/borealtc/ only (Vulpi dataset excluded). "
            f"Excluded MIXED recording (1 run: {mixed_totals['total_mib']:.2f} MiB / "
            f"{mixed_totals['total_mb_decimal']:.2f} MB, {mixed_totals['aligned_duration_min']:.2f} min, "
            "59.2% unlabeled terrain transitions) is omitted from 5-class pure-terrain training."
        ),
        ha="center",
        va="bottom",
        fontsize=9.2,
        color="#444444",
        style="italic",
    )

    fig.subplots_adjust(left=0.075, right=0.975, top=0.90, bottom=0.095, wspace=0.25, hspace=0.34)
    fig.savefig(PLOT_PATH, dpi=200)
    plt.close(fig)


def main() -> None:
    """Run the end-to-end BorealTC dataset audit and generate all outputs."""
    data_dir = validate_borealtc_only_path(BOREALTC_DATA_DIR)
    validate_mvp_runs(data_dir)

    all_files = sorted(p for p in data_dir.rglob("*") if p.is_file())
    total_files_in_borealtc = len(all_files)

    metadata_files = [
        {"name": p.name, "bytes": int(p.stat().st_size)}
        for p in sorted(data_dir.iterdir())
        if p.is_file()
    ]

    # Audit every pure-terrain run
    full_runs_by_terrain: Dict[str, List[Dict[str, Any]]] = {}
    mvp_runs_by_terrain: Dict[str, List[Dict[str, Any]]] = {}
    mvp_per_run: List[Dict[str, Any]] = []

    for terrain in PURE_TERRAINS:
        terrain_dir = resolve_terrain_dir(data_dir, terrain)
        discovered = discover_runs_in_dir(terrain_dir)
        mvp_id_set = set(MVP_RUNS[terrain])

        terrain_records: List[Dict[str, Any]] = []
        mvp_records: List[Dict[str, Any]] = []
        for run_id, imu_path, pro_path in discovered:
            rec = audit_single_run(terrain, run_id, imu_path, pro_path)
            terrain_records.append(rec)
            if run_id in mvp_id_set:
                mvp_records.append(rec)
                mvp_per_run.append(rec)

        full_runs_by_terrain[terrain] = terrain_records
        mvp_runs_by_terrain[terrain] = mvp_records

    # Audit excluded MIXED folder
    mixed_records: List[Dict[str, Any]] = []
    for folder in EXCLUDED_FOLDERS:
        mixed_dir = resolve_terrain_dir(data_dir, folder)
        for run_id, imu_path, pro_path in discover_runs_in_dir(mixed_dir):
            mixed_records.append(audit_single_run(folder, run_id, imu_path, pro_path))

    # BorealTC 1.7 s partition-based clip counts
    mvp_partitions_by_terrain = {
        t: sum(r["partitions_5s"] for r in mvp_runs_by_terrain[t]) for t in PURE_TERRAINS
    }
    full_partitions_by_terrain = {
        t: sum(r["partitions_5s"] for r in full_runs_by_terrain[t]) for t in PURE_TERRAINS
    }

    mvp_borealtc_slicing = compute_borealtc_partition_clips(mvp_partitions_by_terrain)
    full_borealtc_slicing = compute_borealtc_partition_clips(full_partitions_by_terrain)

    # Per-terrain aggregations
    per_terrain_comparison: Dict[str, Dict[str, Any]] = {}
    for terrain in PURE_TERRAINS:
        mvp_s = mvp_borealtc_slicing["per_terrain"][terrain]
        full_s = full_borealtc_slicing["per_terrain"][terrain]

        mvp_agg = aggregate_runs(
            mvp_runs_by_terrain[terrain],
            hom_clips=mvp_s["homogeneous_clips"],
            non_hom_clips=mvp_s["non_homogeneous_clips"],
            n_slides_per_partition=mvp_s["n_slides_per_partition"],
            effective_stride_s=mvp_s["effective_stride_s"],
        )
        full_agg = aggregate_runs(
            full_runs_by_terrain[terrain],
            hom_clips=full_s["homogeneous_clips"],
            non_hom_clips=full_s["non_homogeneous_clips"],
            n_slides_per_partition=full_s["n_slides_per_partition"],
            effective_stride_s=full_s["effective_stride_s"],
        )
        per_terrain_comparison[terrain] = {
            "mvp_run_ids": list(MVP_RUNS[terrain]),
            "mvp": mvp_agg,
            "full_scale": full_agg,
            "mvp_share_pct": compute_share_pct(mvp_agg, full_agg),
        }

    all_mvp_records = [r for t in PURE_TERRAINS for r in mvp_runs_by_terrain[t]]
    all_full_pure_records = [r for t in PURE_TERRAINS for r in full_runs_by_terrain[t]]
    all_borealtc_csv_records = all_full_pure_records + mixed_records

    mvp_totals = aggregate_runs(
        all_mvp_records,
        hom_clips=mvp_borealtc_slicing["total_homogeneous_clips"],
        non_hom_clips=mvp_borealtc_slicing["total_non_homogeneous_clips"],
    )
    mvp_totals["min_partitions_5s"] = mvp_borealtc_slicing["min_partitions_5s"]
    mvp_totals["five_fold_cv_feasible"] = mvp_borealtc_slicing["five_fold_cv_feasible"]

    full_totals = aggregate_runs(
        all_full_pure_records,
        hom_clips=full_borealtc_slicing["total_homogeneous_clips"],
        non_hom_clips=full_borealtc_slicing["total_non_homogeneous_clips"],
    )
    full_totals["min_partitions_5s"] = full_borealtc_slicing["min_partitions_5s"]
    full_totals["five_fold_cv_feasible"] = full_borealtc_slicing["five_fold_cv_feasible"]

    share_totals = compute_share_pct(mvp_totals, full_totals)

    mixed_totals = aggregate_runs(mixed_records)
    if mixed_records and "imu_label_breakdown" in mixed_records[0]:
        mixed_totals["imu_label_breakdown"] = mixed_records[0]["imu_label_breakdown"]
        mixed_totals["pro_label_breakdown"] = mixed_records[0]["pro_label_breakdown"]
        unlabeled = mixed_totals["imu_label_breakdown"]["unlabeled_nan"]
        mixed_totals["unlabeled_imu_pct"] = round(
            100.0 * float(unlabeled) / float(mixed_totals["imu_rows"]), 2
        )

    all_csv_totals = aggregate_runs(all_borealtc_csv_records)

    # Run strict assertions before writing any outputs.
    run_strict_assertions(
        total_files_in_borealtc=total_files_in_borealtc,
        mvp_totals=mvp_totals,
        full_totals=full_totals,
        mixed_totals=mixed_totals,
        per_terrain_comp=per_terrain_comparison,
    )

    manifest: Dict[str, Any] = {
        "dataset": "BorealTC",
        "data_dir_relative": "data/borealtc",
        "vulpi_excluded": True,
        "total_files_in_data_borealtc": total_files_in_borealtc,
        "metadata_files": metadata_files,
        "definitions": {
            "binary_mib": "bytes / (1024 ** 2) = bytes / 1,048,576 (binary mebibytes).",
            "decimal_mb": "bytes / 1,000,000 (decimal megabytes).",
            "imu_duration_s": "Raw motion-sensor span per run: last IMU timestamp minus first IMU timestamp.",
            "union_duration_s": "Combined span across both sensors: max(t_imu_end, t_pro_end) - min(t_imu_start, t_pro_start).",
            "aligned_100hz_rows": (
                "Number of 10 ms (100 Hz) rows after resampling numeric IMU and PRO columns "
                "with mean() and filling edges with ffill().bfill()."
            ),
            "aligned_duration_s": "aligned_100hz_rows / 100.0 seconds.",
            "clips_1_0s_stride_0_5s": (
                "Prior prototype 1.0 s sliding-window clips (100 rows, step 50 rows = 0.5 s): "
                "len(range(0, aligned_100hz_rows - 100 + 1, 50))."
            ),
            "clips_1_7s_direct_stride_0_5s": (
                "Direct 1.7 s sliding-window clips on aligned 100 Hz rows (170 rows, step 50 rows = 0.5 s)."
            ),
            "clips_1_7s_direct_stride_0_1s": (
                "Direct 1.7 s sliding-window clips on aligned 100 Hz rows (170 rows, step 10 rows = 0.1 s)."
            ),
            "partitions_5s": (
                "Non-overlapping 5-second blocks per run from raw 100 Hz IMU rows: imu_rows // 500 "
                "(trailing partial blocks shorter than 5 s are discarded, matching LaRocque et al., IROS 2024)."
            ),
            "borealtc_1_7s_homogeneous_clips": (
                "Official BorealTC class-balanced 1.7 s clips extracted inside 5 s partitions "
                "(PW_len=500, MW_len=170, ST_len=10 -> max 33 slides/partition; each terrain uses "
                "n_slides_c = int((33 * min_partitions) / P_c) slides per partition)."
            ),
        },
        "mvp_runs_config": {terrain: list(MVP_RUNS[terrain]) for terrain in PURE_TERRAINS},
        "borealtc_slicing_summary": {
            "mvp": mvp_borealtc_slicing,
            "full_scale_pure": full_borealtc_slicing,
        },
        "mvp_per_run": mvp_per_run,
        "per_terrain_comparison": per_terrain_comparison,
        "totals": {
            "mvp": mvp_totals,
            "full_scale_pure": full_totals,
            "mvp_share_pct": share_totals,
            "mixed_excluded": mixed_totals,
            "all_borealtc_csv_runs": all_csv_totals,
        },
    }

    MANIFEST_PATH.parent.mkdir(parents=True, exist_ok=True)
    with MANIFEST_PATH.open("w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
        fh.write("\n")

    write_comparison_csv(
        per_terrain_comp=per_terrain_comparison,
        mvp_totals=mvp_totals,
        full_totals=full_totals,
        share_totals=share_totals,
        mixed_totals=mixed_totals,
    )

    generate_comparison_plot(
        per_terrain_comp=per_terrain_comparison,
        mvp_totals=mvp_totals,
        full_totals=full_totals,
        share_totals=share_totals,
        mixed_totals=mixed_totals,
    )

    # Print concise terminal verification summary
    print("=" * 94)
    print("BorealTC-Only Dataset Audit Complete — ALL SELF-ASSERTIONS PASSED")
    print("=" * 94)
    print(
        f"Data directory : data/borealtc/ ({total_files_in_borealtc} files total; "
        "Vulpi dataset absent & actively blocked)"
    )
    print(
        f"{'Terrain':<13} {'MVP/Full Runs':>14} {'MVP/Full MiB':>18} "
        f"{'MVP/Full 1.0s':>16} {'MVP/Full 1.7s Bal.':>20}"
    )
    print("-" * 94)
    for terrain in PURE_TERRAINS:
        m = per_terrain_comparison[terrain]["mvp"]
        f = per_terrain_comparison[terrain]["full_scale"]
        print(
            f"{terrain:<13} {m['runs']:>5d} / {f['runs']:<6d} "
            f"{m['total_mib']:>7.2f} / {f['total_mib']:<8.2f} "
            f"{m['clips_1_0s_stride_0_5s']:>6,d} / {f['clips_1_0s_stride_0_5s']:<7,d} "
            f"{m['borealtc_1_7s_homogeneous_clips']:>7,d} / {f['borealtc_1_7s_homogeneous_clips']:<9,d}"
        )
    print("-" * 94)
    print(
        f"{'TOTAL PURE':<13} {mvp_totals['runs']:>5d} / {full_totals['runs']:<6d} "
        f"{mvp_totals['total_mib']:>7.2f} / {full_totals['total_mib']:<8.2f} "
        f"{mvp_totals['clips_1_0s_stride_0_5s']:>6,d} / {full_totals['clips_1_0s_stride_0_5s']:<7,d} "
        f"{mvp_totals['borealtc_1_7s_homogeneous_clips']:>7,d} / "
        f"{full_totals['borealtc_1_7s_homogeneous_clips']:<9,d}"
    )
    print(
        f"{'MVP SHARE':<13} {share_totals['runs']:>13.2f}% "
        f"{share_totals['total_bytes']:>17.2f}% "
        f"{share_totals['clips_1_0s_stride_0_5s']:>15.2f}% "
        f"{share_totals['borealtc_1_7s_homogeneous_clips']:>19.2f}%"
    )
    mixed_mib_str = f"0.00 / {mixed_totals['total_mib']:.2f}"
    mixed_1s_str = f"0 / {mixed_totals['clips_1_0s_stride_0_5s']:,d}"
    print(
        f"{'MIXED (excl)':<13} {'0 / 1':>14} "
        f"{mixed_mib_str:>18} "
        f"{mixed_1s_str:>16} "
        f"{'excluded':>20}"
    )
    print("=" * 94)
    print(f"Wrote manifest : {MANIFEST_PATH.relative_to(REPO_ROOT)}")
    print(f"Wrote CSV      : {COMPARISON_CSV_PATH.relative_to(REPO_ROOT)}")
    print(f"Wrote plot     : {PLOT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
