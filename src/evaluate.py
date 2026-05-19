"""Unified evaluation utilities and plotting.

This module provides higher-level helpers used by the top-level
``evaluate.py`` script: a single function that produces a method's row in the
results table, helpers to plot reliability diagrams and OOD-uncertainty
histograms, and a small dataclass to bundle the per-method outputs.

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional

import matplotlib.pyplot as plt
import numpy as np
import torch

from .calibration import (
    ReliabilityData,
    expected_calibration_error,
    reliability_curve,
)


@dataclass
class MethodResult:
    """Bundled in-distribution and OOD diagnostics for one UQ method.

    Attributes:
        name: Display name of the method.
        accuracy: Top-1 accuracy on the in-distribution test set.
        ece: Expected Calibration Error on the in-distribution test set.
        mean_id_uncertainty: Mean predictive entropy on in-distribution data.
        mean_ood_uncertainty: Mean predictive entropy on OOD data.
        reliability: :class:`ReliabilityData` for plotting.
        extras: Optional method-specific scalars (e.g. temperature, coverage).
    """

    name: str
    accuracy: float
    ece: float
    mean_id_uncertainty: float
    mean_ood_uncertainty: float
    reliability: ReliabilityData
    extras: Dict[str, float] = field(default_factory=dict)


def _predictive_entropy(probs: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """Per-sample predictive entropy in nats.

    Args:
        probs: Probabilities ``(N, K)``.
        eps: Stabiliser for the log.

    Returns:
        Tensor of shape ``(N,)``.
    """
    return -(probs * (probs + eps).log()).sum(dim=-1)


def summarise_method(
    name: str,
    id_probs: torch.Tensor,
    id_labels: torch.Tensor,
    ood_probs: torch.Tensor,
    n_bins: int = 15,
    extras: Optional[Dict[str, float]] = None,
) -> MethodResult:
    """Compute the standard diagnostics for one method given its probabilities.

    Args:
        name: Display name of the method.
        id_probs: In-distribution probabilities ``(N, K)``.
        id_labels: In-distribution labels ``(N,)``.
        ood_probs: OOD probabilities ``(M, K)``.
        n_bins: Number of bins for the reliability diagram and ECE.
        extras: Optional method-specific scalars.

    Returns:
        A populated :class:`MethodResult`.
    """
    preds = id_probs.argmax(dim=-1)
    acc = float(preds.eq(id_labels).float().mean().item())
    ece = expected_calibration_error(id_probs, id_labels, n_bins=n_bins)
    rel = reliability_curve(id_probs, id_labels, n_bins=n_bins)
    return MethodResult(
        name=name,
        accuracy=acc,
        ece=ece,
        mean_id_uncertainty=float(_predictive_entropy(id_probs).mean().item()),
        mean_ood_uncertainty=float(_predictive_entropy(ood_probs).mean().item()),
        reliability=rel,
        extras=extras or {},
    )


def plot_reliability(
    result: MethodResult,
    out_path: Path,
) -> None:
    """Save a reliability diagram for a single method.

    Bars show empirical accuracy in each confidence bin; the dashed identity
    line marks perfect calibration. The gap between the bars and the identity
    line is what ECE summarises.

    Args:
        result: A populated :class:`MethodResult`.
        out_path: Destination PNG path.
    """
    rel = result.reliability
    centres = 0.5 * (rel.bin_lowers + rel.bin_uppers)
    width = float((rel.bin_uppers[0] - rel.bin_lowers[0]).item())

    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.bar(
        centres.numpy(),
        rel.bin_accuracies.numpy(),
        width=width * 0.95,
        edgecolor="black",
        alpha=0.85,
        label="accuracy",
    )
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="perfect calibration")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_xlabel("Confidence")
    ax.set_ylabel("Accuracy")
    ax.set_title(f"{result.name} (ECE = {result.ece:.3f})")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_ood_histogram(
    results: Iterable[MethodResult],
    id_entropies: Dict[str, torch.Tensor],
    ood_entropies: Dict[str, torch.Tensor],
    out_path: Path,
) -> None:
    """Save a grid of in-distribution vs OOD predictive-entropy histograms.

    A well-calibrated method should place more mass at higher entropy on the
    OOD (FashionMNIST) set than on the in-distribution (MNIST) set.

    Args:
        results: Iterable of :class:`MethodResult` for plot ordering.
        id_entropies: ``{method_name: tensor(N,)}`` of ID entropies.
        ood_entropies: ``{method_name: tensor(M,)}`` of OOD entropies.
        out_path: Destination PNG path.
    """
    results = list(results)
    n = len(results)
    cols = min(n, 3)
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.5 * cols, 3.5 * rows), squeeze=False)
    for i, r in enumerate(results):
        ax = axes[i // cols][i % cols]
        ax.hist(
            id_entropies[r.name].numpy(),
            bins=30,
            alpha=0.6,
            label="MNIST (ID)",
            density=True,
        )
        ax.hist(
            ood_entropies[r.name].numpy(),
            bins=30,
            alpha=0.6,
            label="FashionMNIST (OOD)",
            density=True,
        )
        ax.set_title(r.name)
        ax.set_xlabel("Predictive entropy (nats)")
        ax.set_ylabel("Density")
        ax.legend(fontsize=8)
    # Hide unused axes
    for j in range(n, rows * cols):
        axes[j // cols][j % cols].set_visible(False)
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def results_table(results: Iterable[MethodResult]) -> str:
    """Render a Markdown table summarising every method.

    Args:
        results: Iterable of :class:`MethodResult`.

    Returns:
        A Markdown-formatted table as a string.
    """
    header = (
        "| Method | Accuracy | ECE | Mean entropy (ID) | Mean entropy (OOD) |\n"
        "|---|---|---|---|---|\n"
    )
    rows = []
    for r in results:
        rows.append(
            f"| {r.name} | {r.accuracy:.4f} | {r.ece:.4f} "
            f"| {r.mean_id_uncertainty:.3f} | {r.mean_ood_uncertainty:.3f} |"
        )
    return header + "\n".join(rows) + "\n"


def predictive_entropies(probs: torch.Tensor) -> torch.Tensor:
    """Public alias for :func:`_predictive_entropy`."""
    return _predictive_entropy(probs)
