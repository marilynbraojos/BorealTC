"""
deep_ensemble_model.py
======================

Summary
-------
This file implements the Deep Ensemble baseline—a team of three independent
1D Convolutional Neural Networks—used to classify Husky A200 terrain data and
measure prediction uncertainty by checking how much the three models agree or
disagree. It is used as the gold-standard scientific benchmark against our
single-pass Evidential Deep Learning (EDL) model so we can compare both
uncertainty quality (accuracy and fault detection) and computing cost (model
size, FLOPs, and speed) on an identical underlying network architecture.

High-Level Data Flow
--------------------
1. Receive a batch of 1-second sensor clips of shape (batch_size, 10, 100).
2. Run the exact same clips independently through M = 3 separate 1D-CNN models,
   each initialized with a different random starting point and shuffled data.
3. Divide each model's 5 raw scores by a calibration temperature and convert
   them into terrain probabilities (summing to 1) using Softmax.
4. Stack the 3 models' probability tables into shape (3, batch_size, 5) and
   average them to get the ensemble's final terrain prediction.
5. Measure uncertainty from the spread and disagreement of those probabilities
   (Total Entropy, Aleatoric Uncertainty, Epistemic Mutual Information, and
   member standard deviation), scaled onto a 0-to-1 range matching EDL.
"""

# Import type hints so function inputs and outputs are clearly documented
from typing import Dict, List, Optional, Tuple
# Import Python's math library to compute ln(5) for normalizing entropy to [0, 1]
import math
# Import PyTorch core library for tensors and math
import torch
# Import PyTorch neural network building blocks
import torch.nn as nn
# Import PyTorch stateless activation functions (softmax)
import torch.nn.functional as F


# Define a single standard Softmax 1D-CNN member (3 copies of this make up the ensemble)
class SoftmaxClassifier1D(nn.Module):
    """Single 1D-CNN classifier with the exact same backbone as EvidentialClassifier1D."""

    # Initialize the convolutional layers and fully connected classifier head
    def __init__(
        self,
        in_channels: int = 10,                                  # Number of sensor input channels
        num_classes: int = 5,                                   # Number of terrain classes
        hidden_dim: int = 64,                                   # Hidden layer width in decision head
        conv_channels: Tuple[int, int, int] = (32, 64, 128),    # Channel widths of the 3 convolutional blocks
    ):
        # Initialize PyTorch's base nn.Module class
        super().__init__()
        # Save the number of terrain classes (5) and architectural dimensions
        self.num_classes = num_classes
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.conv_channels = tuple(conv_channels)
        c1, c2, c3 = self.conv_channels
        self.feat_dim = c3

        # Build the exact same 3-stage 1D-CNN feature extractor used in edl_model.py for a fair benchmark
        self.features = nn.Sequential(
            # Block 1: scan 50 ms windows across all 10 sensors to produce c1 (default 32) pattern maps
            nn.Conv1d(in_channels, c1, kernel_size=5, padding=2),
            # Normalize the c1 pattern maps so all channels share a consistent scale
            nn.BatchNorm1d(c1),
            # Replace negative values with 0 to add non-linearity
            nn.ReLU(),
            # Downsample timeline from 100 steps to 50 steps by keeping peak values
            nn.MaxPool1d(2),

            # Block 2: scan 100 ms windows across the c1 maps to extract c2 (default 64) mid-level motion patterns
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            # Normalize the c2 feature maps
            nn.BatchNorm1d(c2),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Downsample timeline again from 50 steps down to 25 steps
            nn.MaxPool1d(2),

            # Block 3: scan 3-step windows across the c2 maps to extract c3 (default 128) high-level terrain features
            nn.Conv1d(c2, c3, kernel_size=3, padding=1),
            # Normalize the c3 high-level feature maps
            nn.BatchNorm1d(c3),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Average each of the c3 maps across all 25 time steps into 1 summary number -> (B, c3, 1)
            nn.AdaptiveAvgPool1d(1),
        )

        # Build the 2-layer decision head turning the c3-number summary into 5 raw terrain scores
        self.classifier = nn.Sequential(
            # Project c3 summary features down to hidden_dim (default 64) hidden features
            nn.Linear(c3, hidden_dim),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Randomly drop 30% of hidden units during training to reduce overfitting
            nn.Dropout(0.3),
            # Output 5 unbounded terrain scores (logits), one per terrain class
            nn.Linear(hidden_dim, num_classes),
        )

    # Forward pass for a single ensemble member: sensor clip -> 5 raw terrain scores
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract the c3-number summary and remove the length-1 trailing axis -> shape (B, c3)
        feat = self.features(x).squeeze(-1)
        # Produce 5 raw scores (logits) -> shape (B, 5)
        logits = self.classifier(feat)
        # Return raw logits for Softmax or CrossEntropyLoss
        return logits


# Define the M=3 Deep Ensemble wrapper that combines 3 independent SoftmaxClassifier1D models
class DeepEnsembleCNN(nn.Module):
    """Deep Ensemble of 3 independent 1D-CNNs with temperature scaling and entropy-based uncertainty."""

    # Initialize the ensemble with M independent networks and a post-hoc calibration temperature
    def __init__(
        self,
        num_members: int = 3,                                   # Number of independent CNNs in the ensemble (M = 3)
        in_channels: int = 10,                                  # Number of sensor channels per clip
        num_classes: int = 5,                                   # Number of terrain classes (K = 5)
        hidden_dim: int = 64,                                   # Hidden layer width inside each member's classifier head
        temperature: float = 1.0,                               # Temperature divider (>1 softens overconfident probabilities)
        conv_channels: Tuple[int, int, int] = (32, 64, 128),    # Channel widths of the 3 convolutional blocks per member
    ):
        # Initialize PyTorch's base nn.Module class
        super().__init__()
        # Store how many networks are in the ensemble
        self.num_members = num_members
        # Store the input channel count
        self.in_channels = in_channels
        # Store the terrain class count
        self.num_classes = num_classes
        # Store hidden width and convolutional channel widths
        self.hidden_dim = hidden_dim
        self.conv_channels = tuple(conv_channels)
        # Register temperature as a non-trainable buffer so it is saved inside model checkpoints
        self.register_buffer("temperature", torch.tensor(float(temperature)))

        # Create a PyTorch ModuleList holding M separate, independently initialized CNNs
        self.members = nn.ModuleList(
            [
                SoftmaxClassifier1D(in_channels, num_classes, hidden_dim, conv_channels=self.conv_channels)
                for _ in range(num_members)
            ]
        )

    # Helper method to update the stored calibration temperature after training
    def set_temperature(self, temp: float):
        # Overwrite the temperature buffer in place with the calibrated value
        self.temperature.fill_(float(temp))

    # Standard forward pass: runs all 3 networks and returns their averaged class probabilities
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # List to collect each member's predicted probability table
        member_probs = []
        # Loop through all M = 3 CNN members one by one (this is why ensembles cost 3x compute)
        for member in self.members:
            # Compute this member's raw scores and divide by temperature to soften overconfidence
            logits = member(x) / self.temperature
            # Convert raw scores into class probabilities that sum to 1 across the 5 terrains
            probs = F.softmax(logits, dim=-1)
            # Save this member's (B, 5) probability table
            member_probs.append(probs)

        # Stack all 3 tables into one 3D tensor of shape (M=3, B, K=5)
        stacked_probs = torch.stack(member_probs, dim=0)
        # Average across the 3 members (dim=0) to produce the final (B, 5) probability table
        mean_probs = torch.mean(stacked_probs, dim=0)
        # Return the ensemble's averaged probabilities
        return mean_probs

    # Disable gradient tracking during evaluation/inference for speed and lower memory usage
    @torch.no_grad()
    # Run all 3 models and decompose their agreement/disagreement into uncertainty scores
    def predict_with_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # List to collect each individual model's probability predictions
        member_probs = []
        # Run the input clip through every CNN member in the ensemble
        for member in self.members:
            # Compute temperature-scaled scores for this member
            logits = member(x) / self.temperature
            # Convert scores into valid probabilities summing to 1
            probs = F.softmax(logits, dim=-1)
            # Store this member's prediction table
            member_probs.append(probs)

        # Stack all M = 3 probability tables into shape (3, B, 5)
        stacked_probs = torch.stack(member_probs, dim=0)

        # Compute the ensemble's consensus probabilities by averaging across the 3 models -> (B, 5)
        mean_probs = torch.mean(stacked_probs, dim=0)
        # Pick the highest consensus probability (confidence) and winning terrain index (preds) -> (B,)
        confidence, preds = torch.max(mean_probs, dim=1)

        # Small safety constant added inside log() to prevent taking log(0) = -infinity
        eps = 1e-8
        # Maximum possible entropy for 5 equally likely classes is ln(5) (~1.609); dividing by it maps scores to [0, 1]
        max_entropy = math.log(self.num_classes)
        # Compute Shannon entropy of the averaged probabilities: 0 when 100% sure, ln(5) when guessing uniformly
        total_entropy = -torch.sum(mean_probs * torch.log(mean_probs + eps), dim=1)
        # Normalize total uncertainty onto a 0-to-1 scale so it can be directly compared to EDL uncertainty
        norm_total_uncertainty = total_entropy / max_entropy

        # Compute Shannon entropy for each of the 3 models individually -> shape (3, B)
        member_entropies = -torch.sum(stacked_probs * torch.log(stacked_probs + eps), dim=2)
        # Average the 3 individual entropies and normalize: captures inherent data noise ("aleatoric uncertainty")
        aleatoric_uncertainty = torch.mean(member_entropies, dim=0) / max_entropy

        # Subtract aleatoric uncertainty from total uncertainty to isolate model disagreement ("epistemic uncertainty")
        epistemic_mi = torch.clamp(norm_total_uncertainty - aleatoric_uncertainty, min=0.0)

        # Also measure raw probability standard deviation across the 3 models averaged over the 5 classes -> (B,)
        prob_std = torch.std(stacked_probs, dim=0).mean(dim=1)

        # Return a dictionary containing predictions and every uncertainty breakdown
        return {
            "probs": mean_probs,                        # Consensus probabilities, shape (B, 5)
            "member_probs": stacked_probs,              # Individual member probabilities, shape (3, B, 5)
            "preds": preds,                             # Predicted terrain class index (0..4), shape (B,)
            "confidence": confidence,                   # Highest consensus probability, shape (B,)
            "uncertainty": norm_total_uncertainty,      # Primary 0-to-1 total uncertainty score, shape (B,)
            "epistemic_mi": epistemic_mi,               # Model-disagreement uncertainty in [0, 1], shape (B,)
            "aleatoric_uncertainty": aleatoric_uncertainty, # Inherent noise uncertainty in [0, 1], shape (B,)
            "disagreement_std": prob_std,               # Mean std across the 3 members, shape (B,)
        }
