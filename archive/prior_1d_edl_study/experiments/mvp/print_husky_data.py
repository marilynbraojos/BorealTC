#!/usr/bin/env python3
"""
print_husky_data.py
===================

Summary
-------
This file is a lightweight sanity-check and inspection script that loads your
Clearpath Husky A200 terrain dataset through `husky_dataloader.py` and prints a
clear, human-readable summary of the data directly to your terminal. It is used
to quickly verify that the raw CSV files are being read, synchronized, sliced
into 1-second windows, and packaged into batches properly before you spend time
training or evaluating any neural network.

High-Level Data Flow
--------------------
1. Call `get_husky_dataloader()` to load 2 runs per terrain and group the
   resulting 1-second sensor clips into shuffled batches of 16 clips.
2. Print an overall dataset summary (folder path, terrain-to-number mapping,
   runs loaded per terrain, total clips, and the 10 sensor column names).
3. Pull one single mini-batch from the DataLoader and print its tensor shapes,
   class labels, terrain names, and source run IDs.
4. Zoom into the very first clip (Sample #0) in that batch and print its first
   5 timestamps (0.00s to 0.04s) side-by-side across all 10 sensors.
5. Compute and print the mean, minimum, and maximum value of every sensor
   channel across the full 1-second clip so you can verify physical units.
"""

import sys
from pathlib import Path

# Ensure the repository root is on Python's import path regardless of how this script is launched
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Import our custom DataLoader factory and the fixed list of 10 sensor channel names
from src.husky_dataloader import get_husky_dataloader, CHANNELS


# Main entry-point function that runs the full inspection walkthrough
def main():
    # Print a top visual banner to separate script output cleanly in the terminal
    print("=" * 70)
    # Print the title of this inspection script
    print("  Loading Husky A200 Terrain Data via PyTorch DataLoader")
    # Print the closing line of the banner
    print("=" * 70)

    # Choose how many 1-second sensor clips to grab at once in a single mini-batch
    batch_size = 16
    # Build the DataLoader and Dataset (loads 2 runs per terrain for a fast sanity check)
    dataloader, dataset = get_husky_dataloader(
        data_dir="data/borealtc",                                    # Root folder containing terrain subfolders
        terrains=["asphalt", "flooring", "ice", "sandy_loam", "snow"],# The 5 pure terrain classes to load
        batch_size=batch_size,                                       # Group 16 clips into each mini-batch
        shuffle=True,                                                # Mix up clip order so batches contain diverse terrains
        window_size=100,                                             # Each clip is 100 steps @ 100 Hz = 1.0 second long
        step_size=50,                                                # Advance 50 steps (0.5 s) between consecutive clips
        max_runs_per_terrain=2,                                      # Limit to 2 runs/terrain so inspection finishes quickly
    )

    # Section 1: Display high-level metadata about the loaded dataset
    print("\n[1] Dataset Summary:")
    # Show which folder on disk the CSVs were loaded from
    print(f"  • Data directory : {dataset.data_dir}")
    # Show the dictionary mapping terrain names to integer IDs (0..4)
    print(f"  • Classes/Labels : {dataset.class_to_idx}")
    # Print header for the per-terrain run counts
    print("  • Runs loaded    :")
    # Loop over each terrain and print how many field runs were found and loaded
    for terrain, count in dataset.runs_summary.items():
        print(f"      - {terrain:<12}: {count} runs")
    # Print total number of 1-second clips extracted across all loaded runs
    print(f"  • Total windows  : {len(dataset):,} samples")
    # Confirm how many 10 ms timesteps make up each clip
    print(f"  • Window length  : {dataset.window_size} timesteps (1.0s @ 100Hz)")
    # Print the exact ordering of the 10 sensor channels
    print(f"  • Channels ({len(CHANNELS)})   : {CHANNELS}")

    # Section 2: Pull a single batch from the DataLoader and inspect its shapes
    print(f"\n[2] Fetching a batch (batch_size={batch_size})...")
    # Ask the DataLoader for the very first batch of 16 clips
    batch = next(iter(dataloader))
    # Extract the 3D sensor tensor of shape [batch_size=16, time_steps=100, channels=10]
    data = batch["data"]
    # Extract the 1D integer terrain label tensor of shape [batch_size=16]
    labels = batch["label"]
    # Extract the list of 16 human-readable terrain names for this batch
    terrains = batch["terrain"]
    # Extract the list of 16 source recording run IDs for this batch
    run_ids = batch["run_id"]

    # Print the shape of the sensor data tensor so you can confirm dimensions
    print(f"  • Batch Data Tensor Shape  : {list(data.shape)}  [batch_size, time_steps, channels]")
    # Print the shape of the integer labels tensor
    print(f"  • Batch Labels Tensor Shape: {list(labels.shape)}")
    # Print the 16 numeric terrain labels inside this batch
    print(f"  • Labels in this batch     : {labels.tolist()}")
    # Print the corresponding 16 terrain names
    print(f"  • Terrains in this batch   : {list(terrains)}")
    # Print which recording run each of the 16 clips came from
    print(f"  • Run IDs                  : {list(run_ids)}")

    # Section 3: Inspect the very first clip (index 0) inside the batch in detail
    print("\n[3] Inspecting Sample #0 in the batch:")
    # Grab Sample #0's terrain name string
    sample_terrain = terrains[0]
    # Grab Sample #0's integer terrain class ID as a plain Python int
    sample_label = labels[0].item()
    # Grab Sample #0's recording run ID
    sample_run = run_ids[0]
    # Grab Sample #0's 2D sensor array of shape [100 timesteps, 10 channels]
    sample_tensor = data[0]

    # Print which terrain and run Sample #0 came from
    print(f"  • Terrain : {sample_terrain.upper()} (Class idx: {sample_label}, Run: {sample_run})")
    # Print the exact tensor shape and floating-point precision (float32)
    print(f"  • Tensor  : shape={sample_tensor.shape}, dtype={sample_tensor.dtype}")
    # Print a sub-header for the first 50 milliseconds (steps 0..4) of raw readings
    print("\n  First 5 timesteps (t = 0.00s to 0.04s):")
    # Format the column names into an aligned table header
    header = f"  {'Step':<5} | {'wx':<8} {'wy':<8} {'wz':<8} | {'ax':<8} {'ay':<8} {'az':<8} | {'curL':<7} {'curR':<7} | {'velL':<7} {'velR':<7}"
    # Print the aligned column header
    print(header)
    # Print a horizontal divider matching the width of the header
    print("  " + "-" * (len(header) - 2))

    # Loop through the first 5 timesteps (t = 0.00s, 0.01s, 0.02s, 0.03s, 0.04s)
    for step in range(5):
        # Convert the 10 tensor values at this timestep into a regular Python list
        vals = sample_tensor[step].tolist()
        # Unpack the 10 numbers into named variables matching CHANNELS order
        wx, wy, wz, ax, ay, az, curL, curR, velL, velR = vals
        # Print one formatted row showing all 10 sensor values at this 10 ms tick
        print(
            f"  {step:<5} | {wx:8.4f} {wy:8.4f} {wz:8.4f} | "
            f"{ax:8.3f} {ay:8.3f} {az:8.3f} | "
            f"{curL:7.2f} {curR:7.2f} | "
            f"{velL:7.3f} {velR:7.3f}"
        )

    # Section 4: Print summary statistics (mean, min, max) across all 100 timesteps of Sample #0
    print("\n  Summary Statistics for Sample #0 across all 100 timesteps:")
    # Print column headers for the channel statistics table
    print(f"  {'Channel':<8} | {'Mean':>10} | {'Min':>10} | {'Max':>10} | Description")
    # Print horizontal divider line
    print("  " + "-" * 65)

    # Human-readable physical description and measurement unit for each of the 10 sensor channels
    descriptions = {
        "wx": "Angular vel X (rad/s)",
        "wy": "Angular vel Y (rad/s)",
        "wz": "Angular vel Z (rad/s)",
        "ax": "Linear acc X (m/s^2)",
        "ay": "Linear acc Y (m/s^2)",
        "az": "Linear acc Z (m/s^2)",
        "curL": "Motor current Left (A)",
        "curR": "Motor current Right (A)",
        "velL": "Wheel speed Left (m/s)",
        "velR": "Wheel speed Right (m/s)",
    }

    # Loop through each of the 10 channels by column index and name
    for col_idx, ch_name in enumerate(CHANNELS):
        # Slice out all 100 timesteps for this single sensor channel
        ch_vals = sample_tensor[:, col_idx]
        # Compute the average reading over the 1-second clip
        mean_val = ch_vals.mean().item()
        # Compute the lowest reading over the 1-second clip
        min_val = ch_vals.min().item()
        # Compute the highest reading over the 1-second clip
        max_val = ch_vals.max().item()
        # Look up the physical meaning and unit of this channel
        desc = descriptions.get(ch_name, "")
        # Print the formatted summary row for this sensor channel
        print(f"  {ch_name:<8} | {mean_val:10.4f} | {min_val:10.4f} | {max_val:10.4f} | {desc}")

    # Print closing completion banner
    print("\n" + "=" * 70)
    print("  Data loader test completed successfully!")
    print("=" * 70)


# Only run main() when this file is executed directly from the terminal (not when imported by another file)
if __name__ == "__main__":
    main()
