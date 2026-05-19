"""End-to-end evaluation script for the prob-ai-uncertainty benchmark.

Loads the checkpoints produced by ``train.py`` and reports, for every
uncertainty quantification method:

  * Top-1 accuracy and Expected Calibration Error on MNIST (in-distribution);
  * Mean predictive entropy on MNIST vs FashionMNIST (out-of-distribution);
  * Reliability diagrams (saved as PNG);
  * Coverage and average set size for conformal prediction.

A Markdown results table and a histogram comparing ID vs OOD entropies are
written to ``--results-dir`` (default ``results/``).

Author: Khadija Khlass
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from src.calibration import (
    TemperatureScaler,
    collect_logits,
    expected_calibration_error,
)
from src.conformal import evaluate_conformal, fit_conformal
from src.ensemble import ensemble_predict, load_ensemble
from src.evaluate import (
    MethodResult,
    plot_ood_histogram,
    plot_reliability,
    predictive_entropies,
    results_table,
    summarise_method,
)
from src.mc_dropout import mc_dropout_predict_loader
from src.models import CNNConfig, SmallCNN
from train import get_loaders, set_seed


def get_ood_loader(
    data_dir: Path,
    batch_size: int = 256,
    num_workers: int = 0,
) -> DataLoader:
    """Return a DataLoader over FashionMNIST as our OOD test set.

    Args:
        data_dir: Directory in which torchvision will cache the data.
        batch_size: Mini-batch size.
        num_workers: Number of DataLoader worker processes.

    Returns:
        A DataLoader yielding ``(image, label)`` pairs. Labels are kept for
        compatibility with ID code paths but are not meaningful for OOD.
    """
    transform = transforms.Compose([transforms.ToTensor()])
    ood = datasets.FashionMNIST(
        str(data_dir), train=False, download=True, transform=transform
    )
    return DataLoader(ood, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def parse_args() -> argparse.Namespace:
    """CLI argument parser."""
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--data-dir", type=Path, default=Path("data"))
    p.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints"))
    p.add_argument("--results-dir", type=Path, default=Path("results"))
    p.add_argument("--n-ensemble", type=int, default=5)
    p.add_argument("--mc-samples", type=int, default=30)
    p.add_argument("--alpha", type=float, default=0.1, help="Conformal miscoverage level.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--val-size", type=int, default=5000)
    p.add_argument("--dropout-p", type=float, default=0.3)
    p.add_argument("--device", type=str,
                   default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--skip-ensemble", action="store_true")
    return p.parse_args()


def main() -> None:
    """Run the full evaluation pipeline and write artefacts to disk."""
    args = parse_args()
    set_seed(args.seed)
    device = torch.device(args.device)
    args.results_dir.mkdir(parents=True, exist_ok=True)

    print(f"device: {device}")
    _, val_loader, test_loader = get_loaders(
        data_dir=args.data_dir,
        val_size=args.val_size,
        seed=args.seed,
    )
    ood_loader = get_ood_loader(args.data_dir)

    config = CNNConfig(dropout_p=args.dropout_p)
    baseline = SmallCNN(config).to(device)
    baseline.load_state_dict(
        torch.load(args.checkpoint_dir / "baseline.pt", map_location=device)
    )
    baseline.eval()

    # --- Collect raw logits once and reuse ----------------------------------
    print("collecting baseline logits...")
    val_logits, val_labels = collect_logits(baseline, val_loader, device)
    test_logits, test_labels = collect_logits(baseline, test_loader, device)
    ood_logits, _ = collect_logits(baseline, ood_loader, device)

    results: List[MethodResult] = []
    id_entropies: Dict[str, torch.Tensor] = {}
    ood_entropies: Dict[str, torch.Tensor] = {}

    # --- 1. Baseline softmax -----------------------------------------------
    baseline_id = F.softmax(test_logits, dim=-1)
    baseline_ood = F.softmax(ood_logits, dim=-1)
    res = summarise_method("Baseline softmax", baseline_id, test_labels, baseline_ood)
    results.append(res)
    id_entropies[res.name] = predictive_entropies(baseline_id)
    ood_entropies[res.name] = predictive_entropies(baseline_ood)

    # --- 2. Temperature scaling --------------------------------------------
    print("fitting temperature scaling...")
    scaler = TemperatureScaler().to(val_logits.device)
    T = scaler.fit(val_logits, val_labels)
    print(f"  fitted T = {T:.3f}")
    ts_id = scaler.predict_proba(test_logits)
    ts_ood = scaler.predict_proba(ood_logits)
    res = summarise_method(
        "Temperature scaling",
        ts_id,
        test_labels,
        ts_ood,
        extras={"temperature": T},
    )
    results.append(res)
    id_entropies[res.name] = predictive_entropies(ts_id)
    ood_entropies[res.name] = predictive_entropies(ts_ood)

    # --- 3. MC Dropout ------------------------------------------------------
    print(f"running MC Dropout with T={args.mc_samples} samples...")
    mc_id = mc_dropout_predict_loader(
        baseline, test_loader, device=device, n_samples=args.mc_samples
    )
    mc_ood = mc_dropout_predict_loader(
        baseline, ood_loader, device=device, n_samples=args.mc_samples
    )
    res = summarise_method("MC Dropout", mc_id.mean_probs, test_labels, mc_ood.mean_probs)
    results.append(res)
    id_entropies[res.name] = mc_id.predictive_entropy
    ood_entropies[res.name] = mc_ood.predictive_entropy

    # --- 4. Deep ensemble ---------------------------------------------------
    if not args.skip_ensemble:
        print("loading deep ensemble...")
        ensemble = load_ensemble(
            n_members=args.n_ensemble,
            save_dir=args.checkpoint_dir / "ensemble",
            config=config,
            map_location=device,
        )
        ens_id = ensemble_predict(ensemble, test_loader, device=device)
        ens_ood = ensemble_predict(ensemble, ood_loader, device=device)
        res = summarise_method(
            "Deep ensemble", ens_id.mean_probs, test_labels, ens_ood.mean_probs
        )
        results.append(res)
        id_entropies[res.name] = ens_id.predictive_entropy
        ood_entropies[res.name] = ens_ood.predictive_entropy

    # --- 5. Conformal prediction (on temperature-scaled baseline probs) ----
    print(f"fitting split conformal predictor (alpha = {args.alpha})...")
    val_probs_ts = scaler.predict_proba(val_logits)
    test_probs_ts = scaler.predict_proba(test_logits)
    conformal = fit_conformal(val_probs_ts, val_labels, alpha=args.alpha)
    report = evaluate_conformal(conformal, test_probs_ts, test_labels)
    print(
        f"  coverage = {report.coverage:.3f}  "
        f"avg set size = {report.average_set_size:.3f}"
    )

    # --- Write artefacts ----------------------------------------------------
    for r in results:
        plot_reliability(
            r,
            args.results_dir / f"reliability_{r.name.lower().replace(' ', '_')}.png",
        )
    plot_ood_histogram(results, id_entropies, ood_entropies, args.results_dir / "ood_entropy.png")

    table = results_table(results)
    conformal_md = (
        "\n### Conformal prediction\n\n"
        f"- Target coverage: {1 - args.alpha:.0%}\n"
        f"- Empirical coverage: **{report.coverage:.3f}**\n"
        f"- Average set size: **{report.average_set_size:.3f}**\n"
        f"- Threshold q̂ = {conformal.qhat:.4f} (n_calib = {conformal.n_calibration})\n"
    )
    (args.results_dir / "metrics.md").write_text(table + conformal_md)

    print("\n" + table + conformal_md)
    print(f"artefacts written to {args.results_dir.resolve()}")


if __name__ == "__main__":
    main()
