"""Convolutional network architectures used across all uncertainty methods.

A single architecture is shared by every method studied in this repository so
that calibration and out-of-distribution behaviour reflect the *inference
procedure* rather than incidental capacity differences. Dropout layers remain
present in every variant; for Monte Carlo Dropout we simply keep them active at
test time (see :mod:`src.mc_dropout`).

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class CNNConfig:
    """Hyper-parameters that define the shared CNN backbone.

    Attributes:
        in_channels: Number of input channels (1 for MNIST / FashionMNIST).
        num_classes: Number of output classes.
        dropout_p: Dropout probability applied after the convolutional block
            and after the first fully-connected layer. Kept above zero so the
            same checkpoint can be reused for MC Dropout inference.
    """

    in_channels: int = 1
    num_classes: int = 10
    dropout_p: float = 0.3


class SmallCNN(nn.Module):
    """A compact LeNet-style CNN suitable for MNIST-scale inputs.

    The architecture is two convolutional blocks followed by two fully
    connected layers. Dropout is inserted after the convolutional stack and
    after the penultimate dense layer so that the same weights can be used as
    a deterministic classifier *or* as the base model for Monte Carlo Dropout.
    """

    def __init__(self, config: CNNConfig | None = None) -> None:
        super().__init__()
        self.config = config or CNNConfig()

        self.features = nn.Sequential(
            nn.Conv2d(self.config.in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.dropout_conv = nn.Dropout2d(p=self.config.dropout_p)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(128 * 7 * 7, 128),
            nn.ReLU(inplace=True),
        )
        self.dropout_fc = nn.Dropout(p=self.config.dropout_p)
        self.head = nn.Linear(128, self.config.num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return raw class logits for a batch of images.

        Args:
            x: Input batch of shape ``(N, C, H, W)``.

        Returns:
            Logits of shape ``(N, num_classes)`` (pre-softmax).
        """
        h = self.features(x)
        h = self.dropout_conv(h)
        h = self.classifier(h)
        h = self.dropout_fc(h)
        return self.head(h)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return softmax probabilities in evaluation mode.

        Args:
            x: Input batch.

        Returns:
            Probabilities of shape ``(N, num_classes)``.
        """
        was_training = self.training
        self.eval()
        probs = F.softmax(self.forward(x), dim=-1)
        if was_training:
            self.train()
        return probs


class EnsembleWrapper(nn.Module):
    """Thin wrapper that exposes an ensemble of :class:`SmallCNN` instances.

    Predictions are formed by averaging the per-model softmax probabilities;
    epistemic uncertainty can be read off from their disagreement. See
    :mod:`src.ensemble` for training utilities.
    """

    def __init__(self, members: Iterable[nn.Module]) -> None:
        super().__init__()
        self.members: nn.ModuleList = nn.ModuleList(list(members))
        if len(self.members) == 0:
            raise ValueError("EnsembleWrapper requires at least one member.")

    def __len__(self) -> int:
        return len(self.members)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the average logit across members.

        Averaging logits is convenient for downstream code that wants a single
        logit tensor; for calibrated probabilities prefer :meth:`predict_proba`
        which averages in probability space.
        """
        stacked = torch.stack([m(x) for m in self.members], dim=0)
        return stacked.mean(dim=0)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Average softmax probabilities across ensemble members.

        Args:
            x: Input batch.

        Returns:
            Mean probabilities of shape ``(N, num_classes)``.
        """
        probs = self.stack_member_probs(x)
        return probs.mean(dim=0)

    @torch.no_grad()
    def stack_member_probs(self, x: torch.Tensor) -> torch.Tensor:
        """Return per-member softmax probabilities.

        Args:
            x: Input batch.

        Returns:
            Tensor of shape ``(M, N, num_classes)`` where ``M`` is the number
            of ensemble members.
        """
        per_member: List[torch.Tensor] = []
        for m in self.members:
            was_training = m.training
            m.eval()
            per_member.append(F.softmax(m(x), dim=-1))
            if was_training:
                m.train()
        return torch.stack(per_member, dim=0)
