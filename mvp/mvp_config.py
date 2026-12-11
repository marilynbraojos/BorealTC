"""Single source of truth for the BorealTC-only 10-run MVP workspace.

This configuration module defines:
- The BorealTC dataset path (``data/borealtc``) and an active guard that blocks
  any reference to the Vulpi dataset.
- The 5 pure terrain classes, 10 sensor channels (6 IMU + 4 proprioceptive),
  and both the prior 1.0 s prototype window settings and the original BorealTC
  1.7 s 2D-CNN window/partition settings (LaRocque et al., IROS 2024).
- The exact 10 prototype runs (2 per terrain) matching the prior MVP subset.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Tuple, Union

# ---------------------------------------------------------------------------
# Workspace paths
# ---------------------------------------------------------------------------
REPO_ROOT: Path = Path(__file__).resolve().parent.parent
MVP_DIR: Path = Path(__file__).resolve().parent
BOREALTC_DATA_DIR: Path = REPO_ROOT / "data" / "borealtc"

# ---------------------------------------------------------------------------
# Dataset scope & terrain classes
# ---------------------------------------------------------------------------
PURE_TERRAINS: Tuple[str, ...] = (
    "asphalt",
    "flooring",
    "ice",
    "sandy_loam",
    "snow",
)
EXCLUDED_FOLDERS: Tuple[str, ...] = ("mixed",)

# Explicit guard keyword list: this MVP strictly uses data/borealtc/ only.
FORBIDDEN_DATASET_KEYWORDS: Tuple[str, ...] = ("vulpi",)

# ---------------------------------------------------------------------------
# Sensor channels (Husky A200 wheeled robot: 6 motion + 4 wheel/motor signals)
# ---------------------------------------------------------------------------
IMU_CHANNELS: Tuple[str, ...] = ("wx", "wy", "wz", "ax", "ay", "az")
PRO_CHANNELS: Tuple[str, ...] = ("curL", "curR", "velL", "velR")
CHANNELS: Tuple[str, ...] = IMU_CHANNELS + PRO_CHANNELS

# ---------------------------------------------------------------------------
# Sampling, windowing, and cross-validation parameters
# ---------------------------------------------------------------------------
TARGET_HZ: int = 100
RESAMPLE_RULE: str = "10ms"

# Prior 1D-CNN prototype sliding-window parameters (1.0 s clip, 0.5 s step)
PRIOR_WINDOW_S: float = 1.0
PRIOR_STRIDE_S: float = 0.5
PRIOR_WINDOW_STEPS: int = int(round(PRIOR_WINDOW_S * TARGET_HZ))  # 100
PRIOR_STRIDE_STEPS: int = int(round(PRIOR_STRIDE_S * TARGET_HZ))  # 50

# Original BorealTC 2D-CNN parameters (LaRocque et al., IROS 2024)
BOREALTC_PART_WINDOW_S: float = 5.0
BOREALTC_PART_WINDOW_STEPS: int = int(round(BOREALTC_PART_WINDOW_S * TARGET_HZ))  # 500
BOREALTC_WINDOW_S: float = 1.7
BOREALTC_WINDOW_STEPS: int = int(round(BOREALTC_WINDOW_S * TARGET_HZ))  # 170
BOREALTC_BASE_STRIDE_S: float = 0.1
BOREALTC_BASE_STRIDE_STEPS: int = int(round(BOREALTC_BASE_STRIDE_S * TARGET_HZ))  # 10
BOREALTC_DIRECT_STRIDE_S: float = 0.5
BOREALTC_DIRECT_STRIDE_STEPS: int = int(round(BOREALTC_DIRECT_STRIDE_S * TARGET_HZ))  # 50
BOREALTC_N_FOLDS: int = 5
BOREALTC_RANDOM_STATE: int = 21

# ---------------------------------------------------------------------------
# Exact 10 prototype runs (2 compact runs per terrain matching the prior MVP)
# ---------------------------------------------------------------------------
MVP_RUNS: Dict[str, Tuple[str, ...]] = {
    "asphalt": ("00", "02"),
    "flooring": ("01", "02"),
    "ice": ("04", "07"),
    "sandy_loam": ("00", "09"),
    "snow": ("00", "04"),
}


def _contains_forbidden_keyword(text: str) -> str | None:
    """Return the matched forbidden keyword (lowercase) if found, else None."""
    lowered = text.lower()
    for keyword in FORBIDDEN_DATASET_KEYWORDS:
        if keyword.lower() in lowered:
            return keyword
    return None


def validate_borealtc_only_path(path: Union[str, Path]) -> Path:
    """Ensure ``path`` points strictly to BorealTC data with zero Vulpi references.

    Checks performed:
    1. Rejects any raw or resolved path containing a forbidden keyword (``vulpi``).
    2. Verifies ``REPO_ROOT / "data" / "vulpi"`` (and any forbidden entry in
       ``REPO_ROOT / "data"``) does not exist on disk.
    3. Verifies ``path`` exists, is a directory, and contains no subdirectory
       or file whose name contains a forbidden keyword.

    Raises:
        ValueError: If any forbidden dataset reference is detected or ``path``
            is not a directory.
        FileNotFoundError: If ``path`` does not exist on disk.
    """
    raw_str = str(path)
    matched = _contains_forbidden_keyword(raw_str)
    if matched is not None:
        raise ValueError(
            f"Forbidden dataset reference detected ({matched!r}) in path "
            f"{raw_str!r}. This MVP strictly uses data/borealtc/ only."
        )

    candidate = Path(path)
    if not candidate.is_absolute():
        candidate = REPO_ROOT / candidate
    resolved = candidate.resolve()

    matched_resolved = _contains_forbidden_keyword(str(resolved))
    if matched_resolved is not None:
        raise ValueError(
            f"Forbidden dataset reference detected ({matched_resolved!r}) in "
            f"resolved path {str(resolved)!r}. This MVP strictly uses "
            "data/borealtc/ only."
        )

    # Enforce the clean BorealTC-only workspace invariant on disk.
    data_root = REPO_ROOT / "data"
    forbidden_sibling = data_root / "vulpi"
    if forbidden_sibling.exists():
        raise ValueError(
            f"Forbidden dataset directory exists on disk at {str(forbidden_sibling)!r}. "
            "This MVP strictly uses data/borealtc/ only."
        )
    if data_root.is_dir():
        for entry in data_root.iterdir():
            matched_entry = _contains_forbidden_keyword(entry.name)
            if matched_entry is not None:
                raise ValueError(
                    f"Forbidden dataset entry ({matched_entry!r}) found under "
                    f"{str(data_root)!r}: {entry.name!r}."
                )

    if not resolved.exists():
        raise FileNotFoundError(
            f"BorealTC data directory does not exist: {str(resolved)!r}"
        )
    if not resolved.is_dir():
        raise ValueError(
            f"BorealTC data path is not a directory: {str(resolved)!r}"
        )

    # Verify no subdirectory or file inside the target directory references vulpi.
    for entry in resolved.rglob("*"):
        matched_child = _contains_forbidden_keyword(entry.name)
        if matched_child is not None:
            raise ValueError(
                f"Forbidden dataset reference ({matched_child!r}) found inside "
                f"{str(resolved)!r}: {str(entry)!r}."
            )

    return resolved


def resolve_terrain_dir(data_dir: Path, terrain_name: str) -> Path:
    """Resolve a terrain subdirectory inside ``data_dir`` case-insensitively."""
    target_lower = terrain_name.lower()
    for child in sorted(data_dir.iterdir()):
        if child.is_dir() and child.name.lower() == target_lower:
            return child
    raise FileNotFoundError(
        f"Terrain subdirectory {terrain_name!r} not found under {str(data_dir)!r}"
    )


def validate_mvp_runs(
    data_dir: Union[str, Path] = BOREALTC_DATA_DIR,
) -> Dict[str, List[Tuple[str, Path, Path]]]:
    """Verify every MVP run has both ``imu_<id>.csv`` and ``pro_<id>.csv`` on disk.

    Returns:
        Mapping from lowercase terrain name to a list of
        ``(run_id, imu_csv_path, pro_csv_path)`` tuples.
    """
    resolved_dir = validate_borealtc_only_path(data_dir)
    verified: Dict[str, List[Tuple[str, Path, Path]]] = {}

    if set(MVP_RUNS.keys()) != set(PURE_TERRAINS):
        raise ValueError(
            f"MVP_RUNS terrains {sorted(MVP_RUNS.keys())} do not match "
            f"PURE_TERRAINS {sorted(PURE_TERRAINS)}."
        )

    for terrain in PURE_TERRAINS:
        terrain_dir = resolve_terrain_dir(resolved_dir, terrain)
        run_entries: List[Tuple[str, Path, Path]] = []
        for run_id in MVP_RUNS[terrain]:
            imu_path = terrain_dir / f"imu_{run_id}.csv"
            pro_path = terrain_dir / f"pro_{run_id}.csv"
            if not imu_path.is_file():
                raise FileNotFoundError(
                    f"Missing IMU CSV for MVP run {terrain}/{run_id}: {str(imu_path)!r}"
                )
            if not pro_path.is_file():
                raise FileNotFoundError(
                    f"Missing PRO CSV for MVP run {terrain}/{run_id}: {str(pro_path)!r}"
                )
            run_entries.append((run_id, imu_path, pro_path))
        verified[terrain] = run_entries

    return verified


def _run_self_test() -> None:
    """Execute built-in guard and file-presence self-checks."""
    resolved_dir = validate_borealtc_only_path(BOREALTC_DATA_DIR)

    # Confirm the explicit guard rejects any Vulpi path string.
    for forbidden_probe in ("data/vulpi", "/tmp/VULPI/dataset", "borealtc_vs_vulpi"):
        try:
            validate_borealtc_only_path(forbidden_probe)
        except ValueError:
            pass
        else:
            raise AssertionError(
                f"Guard failed to raise ValueError for forbidden path {forbidden_probe!r}"
            )

    verified_runs = validate_mvp_runs(resolved_dir)
    total_runs = sum(len(entries) for entries in verified_runs.values())
    total_csvs = total_runs * 2
    assert total_runs == 10, f"Expected 10 MVP runs, got {total_runs}"
    assert total_csvs == 20, f"Expected 20 MVP CSV files, got {total_csvs}"

    print("BorealTC-Only MVP Configuration Self-Test: PASSED")
    print(f"  Verified BorealTC directory : {resolved_dir}")
    print("  Vulpi guard check           : PASSED (ValueError raised on all probes; data/vulpi absent)")
    print(f"  Verified MVP runs           : {total_runs} runs ({total_csvs} CSV files across {len(PURE_TERRAINS)} terrains)")
    for terrain in PURE_TERRAINS:
        ids = ", ".join(run_id for run_id, _, _ in verified_runs[terrain])
        print(f"    - {terrain:<11s}: runs [{ids}]")


if __name__ == "__main__":
    _run_self_test()
