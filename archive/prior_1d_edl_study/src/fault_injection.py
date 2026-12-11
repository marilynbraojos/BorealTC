"""
fault_injection.py
==================

Summary
-------
This file intentionally injects realistic hardware and signal faults into clean
Clearpath Husky A200 sensor clips so we can stress-test how well our terrain
classification models recognize degraded or out-of-distribution (OOD) data. It
is used during both fine-tuning (teaching the Evidential Deep Learning model to
flag corrupted data with high uncertainty) and robustness evaluation (testing
how accuracy and uncertainty respond as fault severity increases from 0% to
100% across three real-world failure modes).

High-Level Data Flow
--------------------
1. Receive a clean sensor clip tensor of shape (batch, 10, 100) or (10, 100).
2. Clone the tensor so the original clean test data is never overwritten.
3. Apply one of three controllable faults at a chosen severity percentage:
     - Multiplicative Bias : scales all readings up by (1 + bias_pct).
     - Gaussian Noise      : adds random static scaled to each sensor's natural spread.
     - Sensor Dropout      : zeroes out a fraction of sensor channels or time packets.
4. Return the corrupted tensor with the exact same shape as the clean input so
   it can be passed directly into any trained model.
"""

# Import type hints for clean documentation of accepted modes and optional random seeds
from typing import Literal, Optional, Union
# Import PyTorch to perform fast tensor arithmetic and random mask/noise generation
import torch
# Import NumPy for compatibility with numerical scripts
import numpy as np


# Fault 1: Scale all sensor values by (1 + bias_pct) to simulate calibration drift or gain errors
def apply_multiplicative_bias(
    x: torch.Tensor,   # Clean sensor clip tensor of shape (B, 10, 100) or (10, 100)
    bias_pct: float,   # Fractional bias to add (e.g., 0.10 = +10% scale, 1.00 = +100% / 2x scale)
) -> torch.Tensor:
    """Scales every sensor reading by (1 + bias_pct) to simulate sensor gain or calibration drift."""
    # If severity is 0%, return an untouched copy of the clean data immediately
    if bias_pct == 0.0:
        return x.clone()
    # Compute the multiplier (for example, bias_pct=0.20 becomes scale=1.20)
    scale = 1.0 + float(bias_pct)
    # Multiply every sensor measurement by the scale factor and return the new tensor
    return x * scale


# Fault 2: Add random zero-mean static scaled to each sensor's natural variation
def apply_gaussian_noise(
    x: torch.Tensor,                              # Clean sensor clip tensor of shape (B, 10, 100) or (10, 100)
    noise_pct: float,                             # Noise strength as a fraction of each sensor's own standard deviation
    generator: Optional[torch.Generator] = None,  # Optional seeded random generator so experiments are reproducible
) -> torch.Tensor:
    """Adds random bell-curve noise scaled to each sensor channel's natural spread."""
    # If severity is 0%, return an untouched copy of the clean data immediately
    if noise_pct == 0.0:
        return x.clone()

    # The last tensor axis (-1) always represents the 100-step timeline
    time_dim = -1
    # Measure how much each sensor naturally fluctuates over the 1-second clip (standard deviation)
    std_per_channel = torch.std(x, dim=time_dim, keepdim=True)
    # Prevent multiplying by zero if a sensor happened to be completely flat during the clip
    std_per_channel = torch.clamp(std_per_channel, min=1e-5)

    # Scale each channel's noise amplitude by the requested severity percentage
    noise_sigma = noise_pct * std_per_channel
    # Draw random bell-curve (Gaussian) values matching x's shape/device and scale them by noise_sigma
    noise = torch.randn(x.shape, dtype=x.dtype, device=x.device, generator=generator) * noise_sigma
    # Add the random static onto the clean sensor waveforms and return the corrupted tensor
    return x + noise


# Fault 3: Set a fraction of sensor channels (or time packets) to 0.0 to simulate dead/disconnected sensors
def apply_sensor_dropout(
    x: torch.Tensor,                                 # Clean sensor clip tensor of shape (B, 10, 100) or (10, 100)
    dropout_pct: float,                              # Fraction of sensors (or packets) to silence in [0.0, 1.0]
    mode: Literal["channel", "packet"] = "channel",  # "channel" kills whole sensors; "packet" drops random time ticks
    generator: Optional[torch.Generator] = None,     # Optional seeded random generator for reproducibility
) -> torch.Tensor:
    """Zeroes out a chosen fraction of sensors or time steps to simulate hardware disconnects."""
    # If severity is 0%, return an untouched copy of the clean data immediately
    if dropout_pct == 0.0:
        return x.clone()

    # Copy the input tensor so zeroing channels here does not damage the caller's clean data
    x_faulty = x.clone()
    # Check whether the input is a mini-batch (3D: batch, channels, time) or one single clip (2D: channels, time)
    is_batched = (x.ndim == 3)

    # Mode A ("channel"): silence entire sensor channels across the full 1-second clip (e.g., dead wheel encoder)
    if mode == "channel":
        # Read the channel count (10) from axis 1 for batches or axis 0 for a single clip
        channels = x.shape[1] if is_batched else x.shape[0]
        # Convert dropout percentage into an integer number of channels to turn off (e.g., 0.30 * 10 = 3 channels)
        num_to_drop = int(round(dropout_pct * channels))
        # Only modify the tensor if at least 1 channel is scheduled to be dropped
        if num_to_drop > 0:
            # Handle a mini-batch by independently picking random dead sensors for each clip in the batch
            if is_batched:
                # Read how many clips are in this batch
                batch_size = x.shape[0]
                # Loop over every clip in the batch
                for b in range(batch_size):
                    # Randomly shuffle channel numbers 0..9 and pick the first `num_to_drop` channels
                    drop_indices = torch.randperm(channels, generator=generator)[:num_to_drop]
                    # Zero out all 100 timesteps of those selected channels for clip `b`
                    x_faulty[b, drop_indices, :] = 0.0
            else:
                # Handle a single 2D clip (10, 100) by randomly choosing `num_to_drop` channels
                drop_indices = torch.randperm(channels, generator=generator)[:num_to_drop]
                # Zero out all 100 timesteps of those selected channels
                x_faulty[drop_indices, :] = 0.0
    # Mode B ("packet"): silence individual random readings scattered across time (intermittent radio/bus glitches)
    elif mode == "packet":
        # Generate a random True/False mask where values below dropout_pct become False (dropped)
        mask = torch.rand(x.shape, generator=generator, device=x.device) >= dropout_pct
        # Multiply the sensor readings by the 1/0 mask to zero out dropped packets
        x_faulty = x_faulty * mask.to(x.dtype)
    else:
        # Fail loudly with a clear message if an unsupported dropout mode string is passed
        raise ValueError(f"Unknown dropout mode: {mode}")

    # Return the sensor clip with the requested dropout applied
    return x_faulty
