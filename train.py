"""Training script for the prob-ai-uncertainty benchmark.

Trains:
  * one baseline ``SmallCNN`` (also used as the MC Dropout model and as the
    base for temperature scaling and conformal prediction);
  * a deep ensemble of ``--n-ensemble`` independently initialised members.

All artefacts are written under ``--checkpoint-dir`` (default
``checkpoints/``). A held-out validation split is reserved from the MNIST
training set so that temperature scaling and conformal prediction can later
be fit without touching the test set.

Author: Khadija Khlass
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import datasets, transforms

from src.ensemble import train_ensemble
from src.models import CNNConfig, SmallCNN


def set_seed(seed: int) -> None:
    """Seed every relevant RNG for reproducibility.

    Args:
        seed: The integer seed.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_loaders(
    data_dir: Path,
    batch_size: int = 128,
    val_size: int = 5000,
    seed: int = 0,
    num_workers: int = 0,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Build train, validation, and test loaders for MNIST.

    A fixed-size validation split is held out from the MNIST training set;
    this split is reused as the calibration set for temperature scaling and
    conformal prediction at evaluation time.

    Args:
        data_dir: Directory in which torchvision will cache the data.
        batch_size: Mini-batch size for the train loader.
        val_size: Number of training samples reserved for validation.
        seed: Seed used for the train/validation split.
        num_workers: Number of DataLoader worker processes.

    Returns:
        Tuple ``(train_loader, val_loader, test_loader)``.
    """
    transform = transforms.Compose([transforms.ToTensor()])
    full_train = datasets.MNIST(
        str(data_dir), train=True, download=True, transform=transform
    )
    test = datasets.MNIST(
        str(data_dir), train=False, download=True, transform=transform
    )
    g = torch.Generator().manual_seed(seed)
    n_train = len(full_train) - val_size
    train, val = random_split(full_train, [n_train, val_size], generator=g)
    return (
        DataLoader(train, batch_size=batch_size, shuffle=True, num_workers=num_workers),
        DataLoader(val, batch_size=256, shuffle=False, num_workers=num_workers),
        DataLoader(test, batch_size=256, shuffle=False, num_workers=num_workers),
    )


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    device: torch.device,
    epochs: int,
    lr: float,
    log_prefix: str = "",
) -> None:
    """Train a single network with Adam and cross-entropy.

    Args:
        model: The :class:`SmallCNN` to train (mutated in place).
        train_loader: Training DataLoader.
        device: Compute device.
        epochs: Number of passes over the training set.
        lr: Adam learning rate.
        log_prefix: String prepended to log lines (e.g. "[member 2]").
    """
    model.to(device).train()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    for epoch in range(1, epochs + 1):
        total_loss = 0.0
        total_correct = 0
        total = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * x.size(0)
            total_correct += int(logits.argmax(dim=-1).eq(y).sum().item())
            total += x.size(0)
        print(
            f"{log_prefix}epoch {epoch:02d}  "
            f"loss={total_loss / total:.4f}  "
            f"acc={total_correct / total:.4f}"
        )


def parse_args() -> argparse.Namespace:
    """CLI argument parser."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--ensemble-epochs", type=int, default=3)
    p.add_argument("--n-ensemble", type=int, default=5)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--dropout-p", type=float, default=0.3)
    p.add_argument("--skip-ensemble", action="store_true")
    p.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    return p.parse_args()


def main() -> None:
    """Train the baseline classifier and (optionally) the deep ensemble."""
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    args.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    train_loader, val_loader, _ = get_loaders(
        data_dir=args.data_dir,
        batch_size=args.batch_size,
        val_size=args.val_size,
        seed=args.seed,
    )

    config = CNNConfig(dropout_p=args.dropout_p)

    # Baseline / MC Dropout model
    print("== training baseline ==")
    baseline = SmallCNN(config)
    train_one(
        baseline,
        train_loader,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        log_prefix="[baseline] ",
    )
    torch.save(baseline.state_dict(), args.checkpoint_dir / "baseline.pt")

    # Deep ensemble
    if not args.skip_ensemble:
        print(f"== training ensemble of {args.n_ensemble} members ==")

        def _train_member(model: nn.Module, seed: int) -> None:
            set_seed(seed)
            # Each member gets its own data shuffling via a new generator-bound
            # loader; we reuse the same Subset to keep the val split fixed.
            train_subset = train_loader.dataset
            member_loader = DataLoader(
                train_subset,
                batch_size=args.batch_size,
                shuffle=True,
            )
            train_one(
                model,
                member_loader,
                device=device,
                epochs=args.ensemble_epochs,
                lr=args.lr,
                log_prefix=f"[member seed={seed}] ",
            )

        train_ensemble(
            n_members=args.n_ensemble,
            train_fn=_train_member,
            base_seed=args.seed + 1,
            config=config,
            save_dir=args.checkpoint_dir / "ensemble",
        )

    print(f"checkpoints saved to {args.checkpoint_dir.resolve()}")


if __name__ == "__main__":
    main()
