"""Monte Carlo Dropout inference.

Keeping dropout active at test time and averaging predictions over multiple
stochastic forward passes is a tractable approximation to Bayesian inference
for deep networks (Gal & Ghahramani, 2016).

References:
    Gal, Y., & Ghahramani, Z. (2016). Dropout as a Bayesian Approximation:
    Representing Model Uncertainty in Deep Learning. *ICML*.

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MCDropoutOutput:
    """Predictive distribution obtained from MC Dropout.

    Attributes:
        mean_probs: Posterior mean class probabilities ``(N, K)``.
        predictive_entropy: Total predictive uncertainty ``(N,)`` (nats).
        mutual_information: Epistemic component of predictive uncertainty
            ``(N,)`` (nats); equals predictive entropy minus expected entropy.
        sample_probs: Raw per-sample probabilities ``(T, N, K)`` for any
            downstream analysis (e.g. variance estimates).
    """

    mean_probs: torch.Tensor
    predictive_entropy: torch.Tensor
    mutual_information: torch.Tensor
    sample_probs: torch.Tensor


def enable_dropout(model: nn.Module) -> None:
    """Set every Dropout-family module to train mode in-place.

    This is the standard trick that turns a trained deterministic network into
    an approximate Bayesian model at inference time.

    Args:
        model: Any module that may contain dropout layers.
    """
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


@torch.no_grad()
def mc_dropout_predict(
    model: nn.Module,
    x: torch.Tensor,
    n_samples: int = 30,
    eps: float = 1e-12,
) -> MCDropoutOutput:
    """Run ``n_samples`` stochastic forward passes with dropout enabled.

    The returned predictive entropy decomposes into mutual information
    (epistemic) plus expected entropy (aleatoric); see Depeweg et al. (2018)
    for the standard decomposition. We expose mutual information directly as
    a per-input epistemic uncertainty score.

    Args:
        model: A trained network containing dropout layers.
        x: Input batch ``(N, C, H, W)``.
        n_samples: Number of Monte Carlo forward passes.
        eps: Small constant for numerical stability in the log.

    Returns:
        An :class:`MCDropoutOutput` summarising the predictive distribution.
    """
    if n_samples < 1:
        raise ValueError("n_samples must be >= 1.")

    model.eval()
    enable_dropout(model)

    samples = []
    for _ in range(n_samples):
        probs = F.softmax(model(x), dim=-1)
        samples.append(probs)
    sample_probs = torch.stack(samples, dim=0)  # (T, N, K)

    mean_probs = sample_probs.mean(dim=0)  # (N, K)
    predictive_entropy = -(mean_probs * (mean_probs + eps).log()).sum(dim=-1)
    expected_entropy = -(sample_probs * (sample_probs + eps).log()).sum(dim=-1).mean(dim=0)
    mutual_information = predictive_entropy - expected_entropy

    return MCDropoutOutput(
        mean_probs=mean_probs,
        predictive_entropy=predictive_entropy,
        mutual_information=mutual_information,
        sample_probs=sample_probs,
    )


@torch.no_grad()
def mc_dropout_predict_loader(
    model: nn.Module,
    loader: torch.utils.data.DataLoader,
    device: torch.device,
    n_samples: int = 30,
) -> MCDropoutOutput:
    """Apply :func:`mc_dropout_predict` across a full DataLoader.

    Args:
        model: A trained network containing dropout layers.
        loader: DataLoader yielding ``(x, y)`` pairs; labels are ignored.
        device: Device on which to run the model.
        n_samples: Number of Monte Carlo forward passes per input.

    Returns:
        Aggregated :class:`MCDropoutOutput` covering the entire loader. CPU
        tensors are returned to keep memory pressure low for large datasets.
    """
    model.to(device)
    mean_chunks = []
    pe_chunks = []
    mi_chunks = []
    sample_chunks = []
    for x, _ in loader:
        x = x.to(device)
        out = mc_dropout_predict(model, x, n_samples=n_samples)
        mean_chunks.append(out.mean_probs.cpu())
        pe_chunks.append(out.predictive_entropy.cpu())
        mi_chunks.append(out.mutual_information.cpu())
        sample_chunks.append(out.sample_probs.cpu())
    return MCDropoutOutput(
        mean_probs=torch.cat(mean_chunks, dim=0),
        predictive_entropy=torch.cat(pe_chunks, dim=0),
        mutual_information=torch.cat(mi_chunks, dim=0),
        sample_probs=torch.cat(sample_chunks, dim=1),
    )
