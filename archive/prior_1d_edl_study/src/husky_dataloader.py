"""
husky_dataloader.py
===================

Summary
-------
This file turns the raw CSV sensor logs recorded by the Clearpath Husky A200
ground robot into clean, synchronized, fixed-length snapshots of driving data
that a machine learning model can read and learn from. It is used as the single
data-loading foundation across every training, fine-tuning, fault-testing, and
benchmarking script in this project, ensuring that both the Evidential Deep
Learning (EDL) model and the Deep Ensemble baseline always receive identically
formatted 1-second sensor clips labeled with the terrain the robot drove over.

High-Level Data Flow
--------------------
1. Locate terrain folders (asphalt, flooring, ice, sandy_loam, snow) on disk.
2. For each driving run, read its two separate sensor files:
     - Motion sensor (IMU): 100 readings per second (every 10 ms).
     - Wheel/motor sensor (PRO): ~6.5 readings per second (every ~153.8 ms).
3. Align both sensors onto one shared 100-readings-per-second timeline by
   holding each wheel/motor reading steady until the next one arrives.
4. Slice each synchronized driving run into overlapping 1-second clips
   (100 timesteps long, advancing every 0.5 seconds).
5. Rearrange each clip into the shape the neural network expects and package
   clips into shuffled mini-batches via a PyTorch DataLoader.
"""

# Import Path so file and folder locations work reliably across Linux, macOS, and Windows
from pathlib import Path
# Import type hints so readers and editors know what kinds of inputs/outputs each function expects
from typing import List, Optional, Tuple, Union
# Import NumPy to convert pandas tables into fast numerical arrays for machine learning
import numpy as np
# Import Pandas to read CSV spreadsheets and align sensor timestamps on a shared clock
import pandas as pd
# Import PyTorch to store sensor clips as tensors that neural networks can process
import torch
# Import Dataset (base template for custom datasets) and DataLoader (groups samples into batches)
from torch.utils.data import Dataset, DataLoader

# Define the exact 10 sensor columns and their fixed order so every model always sees
# the same measurement at the same column position (0 through 9)
CHANNELS = [
    "wx", "wy", "wz",     # Columns 0-2: Robot spinning speed around X, Y, Z axes (rad/s)
    "ax", "ay", "az",     # Columns 3-5: Robot acceleration/vibration along X, Y, Z axes (m/s^2)
    "curL", "curR",       # Columns 6-7: Electrical current drawn by left and right drive motors (Amps)
    "velL", "velR",       # Columns 8-9: Forward/backward speed of left and right wheels (m/s)
]

# Define the 5 pure, single-terrain classes used for training and testing.
# The "MIXED" folder is left out here because it contains transitions between terrains
# without a ground-truth label for every individual timestamp.
DEFAULT_TERRAINS = ["asphalt", "flooring", "ice", "sandy_loam", "snow"]

# Define the exact 10 small runs (2 per terrain) chosen for the Minimum Viable Product (MVP).
# Picking the two smallest files per terrain keeps the MVP download tiny (~2.7 MB) and balanced.
MVP_RUNS = {
    "asphalt": ["00", "02"],       # Two compact asphalt runs (619 KB and 112 KB -> 120 clips)
    "flooring": ["01", "02"],      # Two compact flooring runs (236 KB and 299 KB -> 88 clips)
    "ice": ["04", "07"],           # Two compact ice runs (216 KB and 222 KB -> 72 clips)
    "sandy_loam": ["00", "09"],    # Two compact sandy loam runs (111 KB and 253 KB -> 60 clips)
    "snow": ["00", "04"],          # Two compact snow runs (275 KB and 261 KB -> 87 clips)
}


# Define a helper function that merges one run's fast IMU table and slower PRO table onto one clock
def align_imu_and_pro(imu_df: pd.DataFrame, pro_df: pd.DataFrame) -> pd.DataFrame:
    """Aligns fast IMU (100 Hz) and slower PRO (~6.5 Hz) tables onto one 100 Hz (10 ms) clock."""
    # Make a copy of the IMU table so our edits do not alter the original table outside this function
    imu_df = imu_df.copy()
    # Make a copy of the PRO table for the same safety reason
    pro_df = pro_df.copy()

    # Turn the IMU "time" column (seconds since start) into a time-based row index for resampling
    imu_df.index = pd.to_timedelta(imu_df["time"], unit="s")
    # Turn the PRO "time" column (seconds since start) into a matching time-based row index
    pro_df.index = pd.to_timedelta(pro_df["time"], unit="s")

    # Remove the old numeric "time" column from IMU now that timestamps live in the row index
    imu_df = imu_df.drop(columns=["time"])
    # Remove the old numeric "time" column from PRO so only the 4 wheel/motor readings remain
    pro_df = pro_df.drop(columns=["time"])

    # Snap IMU readings onto an exact 10 ms grid (100 readings/sec); average duplicates if two land
    # in one 10 ms slot, fill any brief gap with the previous reading (ffill), and fill any start gap (bfill)
    resampled_imu = imu_df.resample("10ms").mean().ffill().bfill()
    # Snap PRO readings (~6.5/sec) onto the exact same 10 ms grid (100/sec); hold each reading
    # steady forward in time (ffill) until the next PRO packet arrives, and fill any start gap (bfill)
    resampled_pro = pro_df.resample("10ms").mean().ffill().bfill()

    # Glue the 6 IMU columns and 4 PRO columns side-by-side by matching timestamps; fill any
    # edge mismatch at the start or end so there are zero blank (NaN) cells
    fused = pd.concat([resampled_imu, resampled_pro], axis=1).ffill().bfill()
    # Return the combined table with its 10 columns locked into the exact order listed in CHANNELS
    return fused[CHANNELS]


# Define the custom PyTorch Dataset class that reads, aligns, and slices all Husky runs into clips
class HuskyDataset(Dataset):
    """PyTorch Dataset that holds all labeled 1-second sensor clips for Husky terrain classification."""

    # Constructor that runs once when HuskyDataset(...) is created to load and prepare all clips
    def __init__(
        self,
        data_dir: Union[str, Path] = "data/borealtc",    # Folder containing the terrain subfolders
        terrains: Optional[List[str]] = None,            # Which terrains to load (None = 5 pure terrains)
        window_size: int = 100,                          # Clip length: 100 steps x 10 ms = 1.0 second
        step_size: int = 50,                             # Slide distance: 50 steps x 10 ms = 0.5 second overlap
        channels_first: bool = False,                    # True -> (10, 100) for 1D-CNN; False -> (100, 10)
        max_runs_per_terrain: Optional[int] = None,      # Optional cap on how many runs to load per terrain
        allowed_runs_per_terrain: Optional[dict] = None, # Optional explicit list of run IDs per terrain (e.g., MVP_RUNS)
    ):
        # Initialize PyTorch's built-in Dataset machinery
        super().__init__()
        # Save the dataset root folder as a Path object for easy subfolder searching
        self.data_dir = Path(data_dir)
        # Save how many 10 ms timesteps belong in each clip
        self.window_size = window_size
        # Save how many 10 ms timesteps to move forward before cutting the next clip
        self.step_size = step_size
        # Save whether clips should be stored as (channels, time) or (time, channels)
        self.channels_first = channels_first

        # Find every subfolder inside data_dir (e.g., ASPHALT, FLOORING, ICE, MIXED, SANDY_LOAM, SNOW) in alphabetical order
        available_dirs = sorted([d for d in self.data_dir.iterdir() if d.is_dir()])
        # Build a dictionary mapping lowercase names ("sandy_loam") to their folder paths on disk
        dir_lookup = {d.stem.lower(): d for d in available_dirs}

        # Check whether the caller asked for a custom terrain list or left it as default (None)
        if terrains is None:
            # Default: keep the 5 pure terrains from DEFAULT_TERRAINS that exist in data_dir
            self.terrains = [t for t in DEFAULT_TERRAINS if t in dir_lookup]
        else:
            # Custom: convert the caller's requested terrain names to lowercase to match dir_lookup
            self.terrains = [t.lower() for t in terrains]

        # Assign each terrain name a unique integer ID (0, 1, 2, 3, 4) because neural networks predict numbers
        self.class_to_idx = {name: idx for idx, name in enumerate(self.terrains)}
        # Build the reverse lookup so integer predictions (0..4) can be translated back to readable names
        self.idx_to_class = {idx: name for name, idx in self.class_to_idx.items()}

        # Create an empty list that will store every extracted 1-second clip and its label/metadata
        self.windows = []
        # Create a summary dictionary to record how many driving runs were loaded for each terrain
        self.runs_summary = {}

        # Loop through each terrain class one by one
        for terrain in self.terrains:
            # Skip this terrain safely if its folder is missing from disk
            if terrain not in dir_lookup:
                continue
            # Grab the filesystem path for this terrain's folder (e.g., data/borealtc/ICE)
            terrain_dir = dir_lookup[terrain]
            # List every IMU recording file in this folder in sorted numerical order (imu_00.csv, imu_01.csv, ...)
            imu_files = sorted(terrain_dir.glob("imu_*.csv"))

            # If an explicit whitelist of run IDs (like MVP_RUNS) was provided for this terrain...
            if allowed_runs_per_terrain and terrain in allowed_runs_per_terrain:
                # Convert the allowed run IDs to a fast lookup set (e.g., {"04", "07"})
                allowed_set = set(allowed_runs_per_terrain[terrain])
                # Keep only the IMU files whose run ID (the part after "imu_") is in allowed_set
                imu_files = [f for f in imu_files if f.stem.split("_")[1] in allowed_set]
            # Otherwise, if a simple numeric cap (max_runs_per_terrain) was requested...
            elif max_runs_per_terrain:
                # Keep only the first N IMU files for this terrain
                imu_files = imu_files[:max_runs_per_terrain]

            # Store the final count of runs loaded for this terrain for reporting and auditing
            self.runs_summary[terrain] = len(imu_files)
            # Look up the integer class label (0..4) for this terrain
            label_idx = self.class_to_idx[terrain]

            # Process each individual driving run for the current terrain
            for imu_path in imu_files:
                # Pull the two-digit run number out of the filename ("imu_04.csv" -> "04")
                run_id = imu_path.stem.split("_")[1]
                # Build the expected path to the matching wheel/motor file ("pro_04.csv")
                pro_path = terrain_dir / f"pro_{run_id}.csv"

                # If the matching PRO file is missing, skip this incomplete run so we don't crash
                if not pro_path.exists():
                    continue

                # Read the raw IMU CSV spreadsheet into a Pandas table
                imu_df = pd.read_csv(imu_path)
                # Read the raw PRO CSV spreadsheet into a Pandas table
                pro_df = pd.read_csv(pro_path)
                # Synchronize both sensors onto one 100 Hz (10 ms) table with 10 columns
                fused_df = align_imu_and_pro(imu_df, pro_df)

                # Convert the 10-column table into a 32-bit floating-point NumPy array (standard precision for PyTorch)
                data_array = fused_df.to_numpy(dtype=np.float32)
                # Count how many total 10 ms rows exist in this driving run
                num_steps = len(data_array)

                # Move a sliding window across the run from start to finish, jumping by step_size each time.
                # Stopping at (num_steps - window_size + 1) guarantees every clip has full length (no short leftovers).
                for start in range(0, num_steps - self.window_size + 1, self.step_size):
                    # Calculate where the current 1-second clip ends
                    end = start + self.window_size
                    # Cut out the slice of shape (100 timesteps, 10 channels)
                    window_slice = data_array[start:end, :]
                    # If the neural network expects channels before time (PyTorch 1D-CNN requirement)...
                    if self.channels_first:
                        # Swap the two axes so shape becomes (10 channels, 100 timesteps)
                        window_slice = window_slice.T

                    # Save the clip as a PyTorch tensor together with its class number, terrain name, and run ID
                    self.windows.append(
                        (
                            torch.from_numpy(window_slice),  # The 1-second multi-sensor tensor
                            label_idx,                       # The numeric terrain label (0..4)
                            terrain,                         # The readable terrain name (e.g., "ice")
                            run_id,                          # Which field run it came from (e.g., "04")
                        )
                    )

    # Required PyTorch method: tells DataLoader how many total clips exist in this dataset
    def __len__(self) -> int:
        # Return the total count of stored 1-second clips
        return len(self.windows)

    # Required PyTorch method: retrieves one clip and its label when DataLoader asks for item `idx`
    def __getitem__(self, idx: int) -> dict:
        # Unpack the stored tensor and metadata tuple at position `idx`
        data_tensor, label, terrain, run_id = self.windows[idx]
        # Package everything into a dictionary so DataLoader can stack many clips into one batch
        return {
            "data": data_tensor,                         # Sensor clip tensor: (10, 100) or (100, 10)
            "label": torch.tensor(label, dtype=torch.long),  # Integer label tensor expected by PyTorch loss functions
            "terrain": terrain,                          # Readable terrain name for logging/debugging
            "run_id": run_id,                            # Source run ID for traceability
        }


# Convenience helper function that builds both the HuskyDataset and its PyTorch DataLoader in one call
def get_husky_dataloader(
    data_dir: Union[str, Path] = "data/borealtc",  # Folder containing the terrain subfolders
    terrains: Optional[List[str]] = None,          # Which terrains to include (None = 5 pure terrains)
    batch_size: int = 32,                          # How many 1-second clips to group into each training/test batch
    shuffle: bool = True,                          # Randomize clip order each pass (True for training, False for testing)
    window_size: int = 100,                        # Clip length in 10 ms steps (100 = 1.0 s)
    step_size: int = 50,                           # Slide stride in 10 ms steps (50 = 0.5 s)
    channels_first: bool = False,                  # True for (batch, 10, 100); False for (batch, 100, 10)
    num_workers: int = 0,                          # Number of extra CPU processes used to load batches in parallel
    max_runs_per_terrain: Optional[int] = None,    # Optional limit on runs loaded per terrain
) -> Tuple[DataLoader, HuskyDataset]:
    """Creates and returns a ready-to-use PyTorch DataLoader alongside its underlying HuskyDataset."""
    # Step 1: Build the dataset object that loads, aligns, and slices the CSV runs into clips
    dataset = HuskyDataset(
        data_dir=data_dir,
        terrains=terrains,
        window_size=window_size,
        step_size=step_size,
        channels_first=channels_first,
        max_runs_per_terrain=max_runs_per_terrain,
    )
    # Step 2: Wrap the dataset in a DataLoader that handles shuffling and stacking clips into mini-batches
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
    )
    # Return both objects so callers can iterate over `dataloader` and inspect class metadata on `dataset`
    return dataloader, dataset
