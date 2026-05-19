"""Calibration diagnostics and temperature scaling.

Implements:

* Expected Calibration Error (ECE) with equal-width confidence bins, following
  Guo et al. (2017), *On Calibration of Modern Neural Networks*.
* Reliability-diagram data (per-bin accuracy and confidence).
* Temperature scaling: a single-parameter post-hoc calibrator fit by
  minimising negative log-likelihood on a held-out validation set.

References:
    Guo, C., Pleiss, G., Sun, Y., & Weinberger, K. Q. (2017).
    On Calibration of Modern Neural Networks. *ICML*.

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ReliabilityData:
    """Per-bin statistics used to plot a reliability diagram.

    Attributes:
        bin_lowers: Lower edge of each confidence bin (length ``M``).
        bin_uppers: Upper edge of each confidence bin (length ``M``).
        bin_confidences: Mean predicted confidence in each bin.
        bin_accuracies: Empirical accuracy in each bin.
        bin_counts: Number of samples falling in each bin.
    """

    bin_lowers: torch.Tensor
    bin_uppers: torch.Tensor
    bin_confidences: torch.Tensor
    bin_accuracies: torch.Tensor
    bin_counts: torch.Tensor


def expected_calibration_error(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> float:
    """Compute the Expected Calibration Error (ECE).

    ECE is the absolute gap between confidence and accuracy, averaged over
    equal-width bins of the top-1 predicted probability and weighted by bin
    occupancy.

    Args:
        probs: Predicted class probabilities of shape ``(N, K)``.
        labels: Ground-truth labels of shape ``(N,)``.
        n_bins: Number of equal-width confidence bins.

    Returns:
        The scalar ECE in :math:`[0, 1]`.
    """
    if probs.ndim != 2:
        raise ValueError("probs must be of shape (N, K).")
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    ece = torch.zeros(1, device=probs.device)
    total = float(labels.numel())
    for lo, hi in zip(bin_lowers, bin_uppers):
        in_bin = (confidences > lo) & (confidences <= hi)
        prop = in_bin.float().sum() / total
        if prop.item() > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += (conf_in_bin - acc_in_bin).abs() * prop
    return float(ece.item())


def reliability_curve(
    probs: torch.Tensor,
    labels: torch.Tensor,
    n_bins: int = 15,
) -> ReliabilityData:
    """Compute per-bin confidence/accuracy statistics for plotting.

    Args:
        probs: Predicted class probabilities of shape ``(N, K)``.
        labels: Ground-truth labels of shape ``(N,)``.
        n_bins: Number of equal-width confidence bins.

    Returns:
        A :class:`ReliabilityData` instance.
    """
    confidences, predictions = probs.max(dim=-1)
    accuracies = predictions.eq(labels).float()

    bin_boundaries = torch.linspace(0.0, 1.0, n_bins + 1, device=probs.device)
    bin_lowers = bin_boundaries[:-1]
    bin_uppers = bin_boundaries[1:]

    bin_confidences = torch.zeros(n_bins, device=probs.device)
    bin_accuracies = torch.zeros(n_bins, device=probs.device)
    bin_counts = torch.zeros(n_bins, device=probs.device)

    for i, (lo, hi) in enumerate(zip(bin_lowers, bin_uppers)):
        in_bin = (confidences > lo) & (confidences <= hi)
        count = in_bin.sum()
        bin_counts[i] = count
        if count.item() > 0:
            bin_confidences[i] = confidences[in_bin].mean()
            bin_accuracies[i] = accuracies[in_bin].mean()

    return ReliabilityData(
        bin_lowers=bin_lowers.cpu(),
        bin_uppers=bin_uppers.cpu(),
        bin_confidences=bin_confidences.cpu(),
        bin_accuracies=bin_accuracies.cpu(),
        bin_counts=bin_counts.cpu(),
    )


class TemperatureScaler(nn.Module):
    """Single-parameter temperature scaling for post-hoc calibration.

    Divides logits by a learned scalar ``T > 0`` chosen to minimise NLL on a
    held-out validation set, then applies softmax. Top-1 predictions are
    invariant to ``T``; only the resulting probabilities change.
    """

    def __init__(self, init_temperature: float = 1.0) -> None:
        super().__init__()
        if init_temperature <= 0:
            raise ValueError("Temperature must be positive.")
        self.log_temperature = nn.Parameter(
            torch.tensor(float(init_temperature)).log()
        )

    @property
    def temperature(self) -> torch.Tensor:
        """The (positive) temperature value used for scaling."""
        return self.log_temperature.exp()

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        """Scale logits by ``1/T``.

        Args:
            logits: Pre-softmax logits of shape ``(N, K)``.

        Returns:
            Temperature-scaled logits, same shape.
        """
        return logits / self.temperature

    def fit(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        max_iter: int = 200,
        lr: float = 0.05,
    ) -> float:
        """Fit ``T`` by minimising NLL on a validation set.

        Args:
            logits: Validation logits ``(N, K)`` from the *uncalibrated* model.
            labels: Validation labels ``(N,)``.
            max_iter: Maximum number of L-BFGS iterations.
            lr: L-BFGS learning rate.

        Returns:
            The fitted temperature as a Python float.
        """
        logits = logits.detach()
        labels = labels.detach()
        optimizer = torch.optim.LBFGS(
            [self.log_temperature], lr=lr, max_iter=max_iter
        )
        criterion = nn.CrossEntropyLoss()

        def closure() -> torch.Tensor:
            optimizer.zero_grad()
            loss = criterion(self.forward(logits), labels)
            loss.backward()
            return loss

        optimizer.step(closure)
        return float(self.temperature.item())

    @torch.no_grad()
    def predict_proba(self, logits: torch.Tensor) -> torch.Tensor:
        """Return calibrated probabilities for given logits."""
        return F.softmax(self.forward(logits), dim=-1)


def collect_logits(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run a model over a dataloader and collect logits and labels.

    Args:
        model: Any module returning class logits.
        loader: A standard PyTorch DataLoader yielding ``(x, y)`` pairs.
        device: Device on which to perform the forward passes.

    Returns:
        A tuple ``(logits, labels)`` of CPU tensors.
    """
    model.eval()
    all_logits = []
    all_labels = []
    with torch.no_grad():
        for x, y in loader:
            x = x.to(device)
            logits = model(x).cpu()
            all_logits.append(logits)
            all_labels.append(y)
    return torch.cat(all_logits, dim=0), torch.cat(all_labels, dim=0)
