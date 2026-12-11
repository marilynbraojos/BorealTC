"""
edl_model.py
============

Summary
-------
This file defines the Evidential Deep Learning (EDL) neural network models and
their training loss functions for classifying terrain from Clearpath Husky A200
sensor clips while simultaneously estimating how uncertain the model is. It is
used across all training, fine-tuning, fault-robustness, and benchmarking
scripts to produce both a terrain prediction (asphalt, flooring, ice, sandy
loam, or snow) and a trustworthy uncertainty score between 0% and 100% in a
single fast pass—allowing the robot to detect unfamiliar or faulty sensor data.

High-Level Data Flow
--------------------
1. Receive a batch of 1-second sensor clips of shape (batch_size, 10, 100).
2. Pass the clips through a 3-layer 1D Convolutional Neural Network to extract
   a compact 128-number summary of the vibration and motor-load patterns.
3. Pass that summary through a 2-layer decision head to produce 5 raw terrain
   scores, then turn them into non-negative "evidence" counts via Softplus.
4. (In FineTunedEvidentialClassifier1D) Measure how far the 128-number summary
   is from normal training terrains using Mahalanobis distance; if the input
   looks abnormal/faulty, smoothly scale the evidence down toward zero.
5. Convert the final evidence counts into Dirichlet parameters (alpha = e + 1),
   class probabilities (alpha / total_strength), and an uncertainty score
   (5 / total_strength) that rises above 90% whenever evidence collapses.
"""

# Import PyTorch core library for tensors and math operations
import torch
# Import PyTorch neural network building blocks (Conv1d, Linear, BatchNorm1d, etc.)
import torch.nn as nn
# Import stateless neural network functions (softplus, one_hot, etc.)
import torch.nn.functional as F
# Import type hints to make function inputs and return types explicit
from typing import Dict, Tuple, Optional


# Define the Baseline Evidential Deep Learning 1D-CNN model
class EvidentialClassifier1D(nn.Module):
    """1D-CNN that outputs non-negative class evidence to estimate both terrain and uncertainty."""

    # Initialize the network layers and configuration when the model is created
    def __init__(
        self,
        in_channels: int = 10,                                  # Number of sensor input channels
        num_classes: int = 5,                                   # Number of terrain classes
        hidden_dim: int = 64,                                   # Hidden layer width in decision head
        conv_channels: Tuple[int, int, int] = (32, 64, 128),    # Channel widths of the 3 convolutional blocks
    ):
        # Initialize PyTorch's base nn.Module class so parameter tracking works
        super().__init__()
        # Store the number of terrain classes (K = 5) for uncertainty calculations later
        self.num_classes = num_classes
        # Store input channel count, decision head width, and convolutional layer widths
        self.in_channels = in_channels
        self.hidden_dim = hidden_dim
        self.conv_channels = tuple(conv_channels)
        c1, c2, c3 = self.conv_channels
        self.feat_dim = c3

        # Build the 3-stage 1D Convolutional feature extractor that reads raw sensor waveforms
        self.features = nn.Sequential(
            # Block 1: scan 50 ms windows (5 steps) across all 10 sensors to produce c1 (default 32) pattern maps
            nn.Conv1d(in_channels, c1, kernel_size=5, padding=2),
            # Normalize the c1 pattern maps so large signals (like currents) don't drown out small ones
            nn.BatchNorm1d(c1),
            # Replace negative responses with zero so the network learns non-linear patterns
            nn.ReLU(),
            # Halve the timeline from 100 steps to 50 steps by keeping the strongest signal in each pair
            nn.MaxPool1d(2),

            # Block 2: scan 100 ms windows across the c1 maps to learn c2 (default 64) mid-level motion/slip patterns
            nn.Conv1d(c1, c2, kernel_size=5, padding=2),
            # Normalize the c2 mid-level feature maps for stable training
            nn.BatchNorm1d(c2),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Halve the timeline again from 50 steps down to 25 steps
            nn.MaxPool1d(2),

            # Block 3: scan 3-step windows across the c2 maps to learn c3 (default 128) high-level terrain signatures
            nn.Conv1d(c2, c3, kernel_size=3, padding=1),
            # Normalize the c3 high-level feature maps
            nn.BatchNorm1d(c3),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Average each of the c3 maps across all 25 time steps into 1 summary number per map -> (B, c3, 1)
            nn.AdaptiveAvgPool1d(1),
        )

        # Build the 2-layer fully connected decision head that turns the c3-number summary into 5 class scores
        self.classifier = nn.Sequential(
            # Compress the c3 summary features into hidden_dim (default 64) hidden decision features
            nn.Linear(c3, hidden_dim),
            # Apply ReLU non-linearity
            nn.ReLU(),
            # Randomly mute 30% of hidden units during training to prevent memorizing noise
            nn.Dropout(0.3),
            # Map the 64 hidden features to 5 raw class scores (one per terrain)
            nn.Linear(hidden_dim, num_classes),
        )

    # Define the forward pass used during training: input sensor clip -> non-negative evidence counts
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Run the input clip (B, 10, 100) through the 3 convolutional blocks -> shape (B, c3, 1)
        feat = self.features(x)
        # Drop the trailing length-1 time dimension so shape becomes (B, c3)
        feat = feat.squeeze(-1)
        # Run the c3-number summary through the decision head to get 5 raw scores -> shape (B, 5)
        logits = self.classifier(feat)
        # Pass raw scores through Softplus so every class evidence value is strictly >= 0
        evidence = F.softplus(logits)
        # Return the (B, 5) evidence tensor
        return evidence

    # Disable gradient tracking during evaluation/inference to save memory and run faster
    @torch.no_grad()
    # Run inference and return terrain prediction, class probabilities, confidence, and uncertainty
    def predict_with_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Compute the non-negative evidence count for each of the 5 terrains
        evidence = self.forward(x)
        # Convert evidence to Dirichlet concentration parameters by adding a base prior of 1 to each class
        alpha = evidence + 1.0
        # Sum all 5 alpha values per sample to obtain total Dirichlet strength S (minimum possible S = 5)
        S = torch.sum(alpha, dim=1, keepdim=True)
        # Compute expected probability for each terrain by dividing its alpha by total strength S
        probs = alpha / S
        # Compute epistemic uncertainty (vacuity) = K / S; equals 1.0 (100%) when evidence is 0, approaches 0 as evidence grows
        uncertainty = self.num_classes / S.squeeze(1)
        # Pick the highest probability (confidence) and the winning terrain index (preds) for each sample
        confidence, preds = torch.max(probs, dim=1)

        # Return a dictionary containing all intermediate and final evidential outputs
        return {
            "evidence": evidence,       # Non-negative evidence per terrain, shape (B, 5)
            "alpha": alpha,             # Dirichlet parameters (e + 1), shape (B, 5)
            "probs": probs,             # Expected terrain probabilities summing to 1, shape (B, 5)
            "uncertainty": uncertainty, # Epistemic uncertainty in (0, 1], shape (B,)
            "confidence": confidence,   # Highest terrain probability, shape (B,)
            "preds": preds,             # Predicted terrain class index (0..4), shape (B,)
        }


# Define the Fine-Tuned Evidential Classifier with a feature-space safety gate for OOD/faulty data
class FineTunedEvidentialClassifier1D(nn.Module):
    """Fine-tuned EDL model that scales down evidence when sensor features fall far outside normal driving data."""

    # Initialize the fine-tuned model, optionally wrapping an already-trained EvidentialClassifier1D
    def __init__(
        self,
        base_model: Optional[EvidentialClassifier1D] = None,  # Pretrained backbone/head to reuse
        in_channels: int = 10,                                # Number of sensor input channels
        num_classes: int = 5,                                 # Number of terrain classes
        hidden_dim: int = 64,                                 # Hidden layer width in decision head
        dist_center: float = 120.0,                           # Distance threshold where the safety gate starts closing
        dist_scale: float = 0.04,                             # How steeply the safety gate closes past dist_center
        conv_channels: Tuple[int, int, int] = (32, 64, 128),  # Channel widths of the 3 convolutional blocks
    ):
        # Initialize PyTorch's base nn.Module class
        super().__init__()
        # Store the number of terrain classes (K = 5)
        self.num_classes = num_classes

        # If a pretrained base_model was passed in, reuse its exact convolutional backbone and decision head
        if base_model is not None:
            self.features = base_model.features
            self.classifier = base_model.classifier
            self.feat_dim = getattr(base_model, "feat_dim", base_model.classifier[0].in_features)
            self.conv_channels = getattr(base_model, "conv_channels", tuple(conv_channels))
        else:
            # Otherwise create a fresh backbone and decision head with identical structure
            base = EvidentialClassifier1D(in_channels, num_classes, hidden_dim, conv_channels=conv_channels)
            self.features = base.features
            self.classifier = base.classifier
            self.feat_dim = base.feat_dim
            self.conv_channels = base.conv_channels

        # Register non-trainable buffers (saved inside checkpoints alongside model weights):
        # Average feature fingerprint ("centroid") for each of the 5 terrains
        self.register_buffer("means", torch.zeros(num_classes, self.feat_dim))
        # Inverse covariance matrix measuring the normal spread and correlation of the learned features
        self.register_buffer("inv_cov", torch.eye(self.feat_dim))
        # Stored distance cutoff where normal data transitions to out-of-distribution data
        self.register_buffer("dist_center", torch.tensor(float(dist_center)))
        # Stored steepness factor controlling how sharply the safety gate shuts
        self.register_buffer("dist_scale", torch.tensor(float(dist_scale)))
        # Flag recording whether the density gate has been calibrated on training data yet
        self.register_buffer("density_initialized", torch.tensor(False))

    # Populate and activate the safety gate buffers using statistics computed from clean training runs
    def set_density_parameters(
        self,
        means: torch.Tensor,
        inv_cov: torch.Tensor,
        dist_center: float = 120.0,
        dist_scale: float = 0.04,
    ):
        # Copy the 5 terrain centroid vectors into the model buffer
        self.means.copy_(means)
        # Copy the 128x128 inverse covariance matrix into the model buffer
        self.inv_cov.copy_(inv_cov)
        # Store the calibrated distance cutoff
        self.dist_center.fill_(float(dist_center))
        # Store the calibrated gate steepness
        self.dist_scale.fill_(float(dist_scale))
        # Flip the flag to True so forward passes now apply the density gate
        self.density_initialized.fill_(True)

    # Forward pass returning density-gated non-negative evidence counts
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Extract the 128-number latent feature summary from the input clip -> shape (B, 128)
        feat = self.features(x).squeeze(-1)
        # Compute the 5 raw terrain scores from the decision head -> shape (B, 5)
        logits = self.classifier(feat)
        # Convert raw scores into raw non-negative evidence -> shape (B, 5)
        raw_evidence = F.softplus(logits)

        # If the safety gate has been calibrated, check how close the clip is to known terrains
        if self.density_initialized:
            # Subtract each of the 5 terrain centroids from each sample's 128-number feature vector -> (B, 5, 128)
            diff = feat.unsqueeze(1) - self.means.unsqueeze(0)
            # Weight the differences by the inverse covariance matrix (Mahalanobis geometry) -> (B, 5, 128)
            diff_inv = torch.matmul(diff, self.inv_cov)
            # Sum element-wise products along the 128 features to get squared distance to each terrain -> (B, 5)
            dist_sq = torch.sum(diff_inv * diff, dim=-1)
            # Keep the shortest distance to any of the 5 known terrain clusters -> (B, 1)
            min_dist_sq, _ = torch.min(dist_sq, dim=1, keepdim=True)
            # Pass distance through a reversed sigmoid: near 1.0 for normal data, near 0.0 for far/faulty data
            gate = torch.sigmoid(-self.dist_scale * (min_dist_sq - self.dist_center))
            # Scale raw evidence by the gate so faulty/unfamiliar inputs collapse toward zero evidence
            evidence = raw_evidence * gate
        else:
            # If the gate is not initialized yet, fall back to using raw evidence unchanged
            evidence = raw_evidence

        # Return the final (B, 5) gated evidence tensor
        return evidence

    # Disable gradient tracking for fast inference
    @torch.no_grad()
    # Run inference and return both raw and gated evidence, gate openness, probabilities, and uncertainty
    def predict_with_uncertainty(self, x: torch.Tensor) -> Dict[str, torch.Tensor]:
        # Extract the 128-number feature summary for each clip -> shape (B, 128)
        feat = self.features(x).squeeze(-1)
        # Compute the 5 raw terrain scores -> shape (B, 5)
        logits = self.classifier(feat)
        # Compute raw non-negative evidence before gating -> shape (B, 5)
        raw_evidence = F.softplus(logits)

        # Apply the Mahalanobis density safety gate if calibrated
        if self.density_initialized:
            # Compute vector differences from every sample to all 5 terrain centroids -> (B, 5, 128)
            diff = feat.unsqueeze(1) - self.means.unsqueeze(0)
            # Apply the inverse covariance matrix -> (B, 5, 128)
            diff_inv = torch.matmul(diff, self.inv_cov)
            # Compute squared Mahalanobis distance to each terrain centroid -> (B, 5)
            dist_sq = torch.sum(diff_inv * diff, dim=-1)
            # Take the distance to the nearest known terrain cluster -> (B, 1)
            min_dist_sq, _ = torch.min(dist_sq, dim=1, keepdim=True)
            # Convert distance into a 0-to-1 trust multiplier (gate) -> (B, 1)
            gate = torch.sigmoid(-self.dist_scale * (min_dist_sq - self.dist_center))
            # Multiply raw evidence by the gate -> (B, 5)
            evidence = raw_evidence * gate
            # Squeeze gate to a 1D vector of shape (B,) for logging and analysis
            gate_val = gate.squeeze(1)
        else:
            # Without calibration, keep raw evidence and report gate = 1.0 (fully open)
            evidence = raw_evidence
            gate_val = torch.ones(x.shape[0], device=x.device)

        # Compute Dirichlet parameters alpha = gated evidence + 1.0 -> shape (B, 5)
        alpha = evidence + 1.0
        # Compute total Dirichlet strength S = sum(alpha) -> shape (B, 1)
        S = torch.sum(alpha, dim=1, keepdim=True)
        # Compute expected terrain probabilities p = alpha / S -> shape (B, 5)
        probs = alpha / S
        # Compute epistemic uncertainty u = K / S in (0, 1] -> shape (B,)
        uncertainty = self.num_classes / S.squeeze(1)
        # Extract winning probability (confidence) and predicted class index (preds) -> shape (B,)
        confidence, preds = torch.max(probs, dim=1)

        # Return full diagnostic dictionary for evaluation and downstream safety logic
        return {
            "evidence": evidence,         # Final gated evidence, shape (B, 5)
            "raw_evidence": raw_evidence, # Pre-gate evidence, shape (B, 5)
            "gate": gate_val,             # Safety gate openness in (0, 1), shape (B,)
            "alpha": alpha,               # Dirichlet concentration parameters, shape (B, 5)
            "probs": probs,               # Expected class probabilities, shape (B, 5)
            "uncertainty": uncertainty,   # Epistemic uncertainty in (0, 1], shape (B,)
            "confidence": confidence,     # Max predicted probability, shape (B,)
            "preds": preds,               # Predicted terrain index (0..4), shape (B,)
        }


# Helper function that computes how far a Dirichlet distribution diverges from a flat "total ignorance" prior
def kl_divergence_dirichlet(alpha: torch.Tensor, num_classes: int) -> torch.Tensor:
    """Measures penalty for putting misleading evidence on wrong terrain classes."""
    # Create a tensor of all 1s representing the uniform "zero evidence" Dirichlet prior Dir(1, 1, 1, 1, 1)
    ones = torch.ones_like(alpha)
    # Sum the predicted alpha values across the 5 classes for each sample -> shape (B, 1)
    sum_alpha = torch.sum(alpha, dim=1, keepdim=True)
    # The sum of the uniform prior Dir(1,...,1) is simply the number of classes K = 5
    sum_ones = torch.tensor(num_classes, dtype=alpha.dtype, device=alpha.device)

    # First closed-form term of Dirichlet KL divergence using log-gamma functions
    term1 = torch.lgamma(sum_alpha) - torch.lgamma(sum_ones)
    # Second closed-form term summing log-gamma differences across each class
    term2 = torch.sum(torch.lgamma(ones) - torch.lgamma(alpha), dim=1, keepdim=True)
    # Third closed-form term weighting excess alpha above 1 by digamma differences
    term3 = torch.sum(
        (alpha - 1.0) * (torch.digamma(alpha) - torch.digamma(sum_alpha)),
        dim=1,
        keepdim=True,
    )
    # Sum the three terms and remove the trailing size-1 dimension -> shape (B,)
    return (term1 + term2 + term3).squeeze(1)


# Evidential Deep Learning training loss combining prediction accuracy with a penalty on false evidence
def edl_loss(
    evidence: torch.Tensor,      # Model output evidence e >= 0 of shape (B, 5)
    targets: torch.Tensor,       # True integer terrain labels (0..4) of shape (B,)
    epoch: int,                  # Current training epoch (used to gradually ramp up the KL penalty)
    num_classes: int,            # Total number of terrain classes (K = 5)
    annealing_epochs: int = 10,  # Number of epochs over which the KL penalty ramps from 0.0 to 1.0
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Computes total EDL loss, expected cross-entropy loss, and KL counter-evidence penalty."""
    # Convert integer labels (e.g., 2) into one-hot vectors (e.g., [0, 0, 1, 0, 0]) -> shape (B, 5)
    y_one_hot = F.one_hot(targets, num_classes=num_classes).float()

    # Convert evidence to Dirichlet parameters alpha = e + 1 -> shape (B, 5)
    alpha = evidence + 1.0
    # Compute total Dirichlet strength S = sum(alpha) per sample -> shape (B, 1)
    S = torch.sum(alpha, dim=1, keepdim=True)

    # Compute expected Bayesian cross-entropy loss: rewards putting high evidence on the true terrain
    loss_ace = torch.sum(y_one_hot * (torch.digamma(S) - torch.digamma(alpha)), dim=1)

    # Replace the true terrain's alpha with 1.0 so the KL penalty ONLY punishes evidence on WRONG terrains
    alpha_tilde = y_one_hot + (1.0 - y_one_hot) * alpha
    # Measure how much misleading evidence was placed on the 4 incorrect terrains -> shape (B,)
    kl = kl_divergence_dirichlet(alpha_tilde, num_classes)

    # Gradually increase the KL penalty weight from 0 to 1 over the first `annealing_epochs` so learning starts smoothly
    annealing_coef = min(1.0, float(epoch) / float(max(1, annealing_epochs)))
    # Combine the accuracy loss and the weighted false-evidence penalty, averaged over the batch
    total_loss = torch.mean(loss_ace + annealing_coef * kl)

    # Return total loss (for backpropagation) plus the two individual components (for progress logging)
    return total_loss, torch.mean(loss_ace), torch.mean(kl)
