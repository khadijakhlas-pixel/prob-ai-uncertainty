# prob-ai-uncertainty

*A comparative study of uncertainty quantification (UQ) methods for image
classification, evaluated on calibration and out-of-distribution behaviour.*

**Author:** Khadija Khlass

---

## Motivation

Modern neural classifiers are typically **highly accurate but poorly
calibrated** — when a softmax model says it is 99% confident, it is often
wrong far more than 1% of the time, especially on inputs that look unlike its
training data. For any safety-critical use of machine learning — medical
imaging, autonomous driving, scientific decision-making — a model that
*knows when it does not know* is at least as important as a model with high
top-1 accuracy.

This project compares five concrete approaches to producing trustworthy
predictive uncertainty on top of the same convolutional backbone:

1. **Baseline softmax classifier** — a deterministic CNN trained with
   cross-entropy. Acts as a reference point; modern softmax classifiers are
   known to be overconfident.
2. **Temperature scaling** — a one-parameter post-hoc calibrator that
   rescales logits before the softmax (Guo et al., 2017).
3. **Monte Carlo Dropout** — leaving dropout layers active at test time and
   averaging over multiple stochastic forward passes; an approximate
   variational inference scheme (Gal & Ghahramani, 2016).
4. **Deep ensembles** — train several networks from different random
   initialisations and aggregate their predictions; member disagreement
   provides an epistemic uncertainty estimate (Lakshminarayanan et al., 2017).
5. **Split conformal prediction** — wrap any base classifier in a calibration
   procedure that returns *prediction sets* with a finite-sample,
   distribution-free coverage guarantee (Angelopoulos & Bates, 2021).

Each method is evaluated on MNIST (in-distribution) and FashionMNIST
(out-of-distribution). A well-calibrated method should not only show low
Expected Calibration Error on MNIST but also assign higher predictive
entropy to FashionMNIST inputs — neither garment is a digit, so the model
ought to be uncertain.

## Methods at a glance

| Method | What it changes | Key reference |
|---|---|---|
| Baseline softmax | None — trained CNN out of the box. | — |
| Temperature scaling | Post-hoc rescaling of logits by a scalar `T` fit on a held-out validation split. | Guo, Pleiss, Sun, & Weinberger (2017), *On Calibration of Modern Neural Networks*, ICML. |
| MC Dropout | Keep dropout active at test time; average over `T` stochastic forward passes. | Gal & Ghahramani (2016), *Dropout as a Bayesian Approximation*, ICML. |
| Deep ensemble | Train `M` independent networks; average their softmax outputs. | Lakshminarayanan, Pritzel, & Blundell (2017), *Simple and Scalable Predictive Uncertainty Estimation*, NeurIPS. |
| Conformal prediction | Convert any classifier into one that returns prediction sets with marginal coverage `1 − α`. | Angelopoulos & Bates (2021), *A Gentle Introduction to Conformal Prediction*, arXiv:2107.07511. |

## Repository structure

```
prob-ai-uncertainty/
├── README.md
├── requirements.txt
├── src/
│   ├── __init__.py
│   ├── models.py          # Shared CNN backbone and ensemble wrapper
│   ├── calibration.py     # ECE, reliability curves, temperature scaling
│   ├── mc_dropout.py      # Monte Carlo Dropout inference
│   ├── ensemble.py        # Deep ensemble training / loading / inference
│   ├── conformal.py       # Split conformal prediction
│   └── evaluate.py        # Unified metrics and plotting helpers
├── train.py               # Train baseline and ensemble members
├── evaluate.py            # Load checkpoints, run every UQ method, write results
└── results/               # Auto-generated metrics.md and plots
```

## Installation

```bash
git clone https://github.com/<your-username>/prob-ai-uncertainty.git
cd prob-ai-uncertainty
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

PyTorch will use a GPU if available, otherwise CPU. All experiments are
designed to run end-to-end on a laptop CPU.

## Reproducing the results

The default configuration is reproducible: every random source is seeded
through `--seed` (default `0`).

```bash
# 1. Train baseline + deep ensemble. ~5 min on CPU for the baseline;
#    a 5-member ensemble takes ~15-25 min on CPU.
python train.py --epochs 3 --n-ensemble 5

# 2. Evaluate all methods, produce reliability diagrams,
#    OOD-entropy histograms, and a Markdown results table.
python evaluate.py --n-ensemble 5
```

Useful flags:

* `--skip-ensemble` — train and evaluate only the baseline / temperature /
  MC Dropout / conformal pipeline (much faster).
* `--mc-samples` — number of stochastic forward passes for MC Dropout
  (default 30).
* `--alpha` — target miscoverage for conformal prediction
  (default 0.10 ⇒ 90% coverage).
* `--device` — force `cpu` or `cuda`.

Artefacts are written to `results/`:

* `metrics.md` — Markdown table of accuracy, ECE, and ID/OOD mean entropy
  for every method, plus the conformal coverage report.
* `reliability_<method>.png` — reliability diagram per method.
* `ood_entropy.png` — predictive-entropy histograms (MNIST vs FashionMNIST).

## Results

Numbers below are from a single full run with `--seed 0`, three training
epochs per network, and a 5-member deep ensemble (CPU; reproduced verbatim
from [`results/metrics.md`](results/metrics.md)).

| Method | Accuracy | ECE | Mean entropy (ID) | Mean entropy (OOD) |
|---|---|---|---|---|
| Baseline softmax     | 0.9904 | 0.0024 | 0.028 | 1.129 |
| Temperature scaling  | 0.9904 | **0.0017** | 0.033 | 1.205 |
| MC Dropout           | 0.9908 | 0.0102 | 0.067 | 1.325 |
| Deep ensemble        | **0.9933** | 0.0052 | 0.037 | 1.298 |

### Conformal prediction

- Target coverage: 90% (α = 0.10)
- **Empirical coverage: 0.905** — within Monte-Carlo noise of the
  finite-sample guarantee
- Average prediction-set size: 0.906
- Threshold q̂ = 0.0072 on 5000 calibration samples

### Discussion

* **Out-of-distribution behaviour is the clearest signal.** Every method
  assigns at least 30× more predictive entropy to FashionMNIST than to
  MNIST (1.1–1.3 nats vs ≤0.07 nats). Deep ensemble and MC Dropout produce
  the most pronounced ID/OOD entropy gap, exactly as their epistemic
  interpretation predicts.
* **Calibration on MNIST is already very good at the baseline.** A small
  CNN trained for only three epochs does not yet overfit hard enough to
  exhibit the textbook overconfidence reported for modern deep networks
  (Guo et al., 2017). Temperature scaling still improves ECE further
  (0.0024 → 0.0017) and the fitted T = 1.08 confirms the model is *mildly*
  overconfident, in line with the trend that motivates the method.
* **MC Dropout has higher ECE here.** This is not a defect of the method:
  MC Dropout averages over noisier predictives and trades some sharpness
  for richer uncertainty. On a task where the deterministic model is
  already near-perfectly calibrated, that trade-off can register as a
  slightly larger ECE while simultaneously *improving* OOD detection
  (highest OOD entropy of all methods).
* **The conformal coverage matches the theory.** Empirical coverage of
  0.905 with target 0.90 is the textbook outcome (Angelopoulos & Bates,
  2021): the guarantee holds, with no distributional assumption on the
  base classifier.

### Reliability diagrams

| Baseline softmax | Temperature scaling |
|:---:|:---:|
| ![Baseline](results/reliability_baseline_softmax.png) | ![Temperature scaling](results/reliability_temperature_scaling.png) |
| **MC Dropout** | **Deep ensemble** |
| ![MC Dropout](results/reliability_mc_dropout.png) | ![Deep ensemble](results/reliability_deep_ensemble.png) |

### In-distribution vs OOD predictive entropy

![OOD entropy histograms](results/ood_entropy.png)

## Implementation notes

* The same `SmallCNN` backbone is shared by every method so calibration
  differences reflect the *inference procedure*, not capacity differences.
* Dropout layers stay in the model even for the deterministic baseline so
  the identical checkpoint can be reused for MC Dropout. The baseline
  inference path simply calls `.eval()`, which disables them.
* The validation split used to fit the temperature is **also** used as the
  conformal calibration set; both are held out from the training data via a
  reproducible `random_split` with the same seed.
* Conformal prediction is applied on top of the temperature-scaled
  probabilities so that the prediction sets reflect calibrated confidence,
  not raw softmax overconfidence. The coverage guarantee holds regardless
  of which base predictor is used.

## License

MIT. See [LICENSE](LICENSE) if added.

## Citation

If you find this benchmark useful for teaching or further research, please
cite the underlying methods listed above.
