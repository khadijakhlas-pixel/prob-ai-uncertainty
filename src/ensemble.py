"""Deep Ensembles for predictive uncertainty.

A deep ensemble is a collection of networks with the same architecture trained
independently from different random initialisations. Disagreement between
members supplies a simple, well-calibrated estimate of epistemic uncertainty
(Lakshminarayanan, Pritzel, & Blundell, 2017).

References:
    Lakshminarayanan, B., Pritzel, A., & Blundell, C. (2017). Simple and
    Scalable Predictive Uncertainty Estimation using Deep Ensembles.
    *NeurIPS*.

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .models import CNNConfig, EnsembleWrapper, SmallCNN


@dataclass
class EnsembleOutput:
    """Aggregated predictions from a deep ensemble.

    Attributes:
        mean_probs: Average member probabilities ``(N, K)``.
        predictive_entropy: Entropy of the mean predictive ``(N,)``.
        mutual_information: Predictive entropy minus mean per-member entropy
            ``(N,)``; an epistemic uncertainty estimator.
        member_probs: Per-member probabilities ``(M, N, K)`` for downstream
            analyses such as variance.
    """

    mean_probs: torch.Tensor
    predictive_entropy: torch.Tensor
    mutual_information: torch.Tensor
    member_probs: torch.Tensor


TrainFn = Callable[[nn.Module, int], None]
"""Type alias: ``train_fn(model, seed)`` trains ``model`` in-place."""


def train_ensemble(
    n_members: int,
    train_fn: TrainFn,
    base_seed: int = 0,
    config: Optional[CNNConfig] = None,
    save_dir: Optional[Path] = None,
) -> EnsembleWrapper:
    """Train ``n_members`` :class:`SmallCNN` instances with different seeds.

    The ``train_fn`` callback owns the optimisation loop and the data; the
    function injected here is responsible only for seeding and bookkeeping.
    Each member is optionally checkpointed to ``save_dir/member_{i}.pt``.

    Args:
        n_members: Number of ensemble members to train.
        train_fn: Callable that mutates a given model and integer seed.
        base_seed: First seed; member ``i`` is trained with ``base_seed + i``.
        config: Optional :class:`CNNConfig` shared across members.
        save_dir: Directory in which to checkpoint each trained member.

    Returns:
        An :class:`EnsembleWrapper` over the trained members.
    """
    if n_members < 1:
        raise ValueError("n_members must be >= 1.")
    members: List[nn.Module] = []
    if save_dir is not None:
        save_dir.mkdir(parents=True, exist_ok=True)
    for i in range(n_members):
        seed = base_seed + i
        torch.manual_seed(seed)
        model = SmallCNN(config)
        train_fn(model, seed)
        if save_dir is not None:
            torch.save(model.state_dict(), save_dir / f"member_{i}.pt")
        members.append(model)
    return EnsembleWrapper(members)


def load_ensemble(
    n_members: int,
    save_dir: Path,
    config: Optional[CNNConfig] = None,
    map_location: Optional[torch.device] = None,
) -> EnsembleWrapper:
    """Reconstruct an ensemble from checkpoints written by :func:`train_ensemble`.

    Args:
        n_members: Number of members to load.
        save_dir: Directory containing ``member_{i}.pt`` files.
        config: Optional architecture override.
        map_location: Optional torch device mapping for ``torch.load``.

    Returns:
        An :class:`EnsembleWrapper` populated with the saved weights.
    """
    members: List[nn.Module] = []
    for i in range(n_members):
        model = SmallCNN(config)
        state = torch.load(
            save_dir / f"member_{i}.pt", map_location=map_location
        )
        model.load_state_dict(state)
        members.append(model)
    return EnsembleWrapper(members)


@torch.no_grad()
def ensemble_predict(
    ensemble: EnsembleWrapper,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    eps: float = 1e-12,
) -> EnsembleOutput:
    """Compute aggregated predictions and uncertainty across an ensemble.

    Args:
        ensemble: An :class:`EnsembleWrapper`.
        loader: DataLoader yielding ``(x, y)`` pairs; labels are ignored.
        device: Device on which to run inference.
        eps: Numerical stabiliser used in entropy computations.

    Returns:
        An :class:`EnsembleOutput` on CPU.
    """
    ensemble.to(device)
    for m in ensemble.members:
        m.eval()

    mean_chunks = []
    pe_chunks = []
    mi_chunks = []
    member_chunks = []
    for x, _ in loader:
        x = x.to(device)
        per_member = ensemble.stack_member_probs(x)  # (M, N, K)
        mean_probs = per_member.mean(dim=0)
        predictive_entropy = -(mean_probs * (mean_probs + eps).log()).sum(dim=-1)
        expected_entropy = -(per_member * (per_member + eps).log()).sum(dim=-1).mean(dim=0)
        mutual_information = predictive_entropy - expected_entropy

        mean_chunks.append(mean_probs.cpu())
        pe_chunks.append(predictive_entropy.cpu())
        mi_chunks.append(mutual_information.cpu())
        member_chunks.append(per_member.cpu())

    return EnsembleOutput(
        mean_probs=torch.cat(mean_chunks, dim=0),
        predictive_entropy=torch.cat(pe_chunks, dim=0),
        mutual_information=torch.cat(mi_chunks, dim=0),
        member_probs=torch.cat(member_chunks, dim=1),
    )
