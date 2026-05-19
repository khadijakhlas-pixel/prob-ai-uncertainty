"""Split (inductive) conformal prediction for classification.

Given a held-out calibration set, conformal prediction wraps any base
classifier in a procedure that returns *prediction sets* with a finite-sample,
distribution-free marginal coverage guarantee:

.. math::
   \\mathbb{P}\\bigl(Y_{n+1} \\in \\hat{C}(X_{n+1})\\bigr) \\geq 1 - \\alpha.

This module implements the standard score :math:`s(x, y) = 1 - p_y(x)` (one
minus the predicted probability of the true class), as recommended in the
introductory treatment by Angelopoulos & Bates (2021).

References:
    Angelopoulos, A. N., & Bates, S. (2021). A Gentle Introduction to
    Conformal Prediction and Distribution-Free Uncertainty Quantification.
    arXiv:2107.07511.

Author: Khadija Khlass
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch


@dataclass
class ConformalCalibrator:
    """Fitted split-conformal predictor using the 1 - p_y score.

    Attributes:
        qhat: The :math:`(1-\\alpha)(n+1)/n` empirical quantile of calibration
            scores; used as the inclusion threshold at prediction time.
        alpha: The miscoverage level for which ``qhat`` was computed.
        n_calibration: Number of calibration samples used.
    """

    qhat: float
    alpha: float
    n_calibration: int

    def predict_sets(self, probs: torch.Tensor) -> torch.Tensor:
        """Return a boolean mask of prediction sets.

        Args:
            probs: Test probabilities ``(N, K)``.

        Returns:
            Boolean tensor ``(N, K)``; ``True`` means the class is included in
            the prediction set.
        """
        scores = 1.0 - probs
        return scores <= self.qhat


def fit_conformal(
    cal_probs: torch.Tensor,
    cal_labels: torch.Tensor,
    alpha: float = 0.1,
) -> ConformalCalibrator:
    """Compute the conformal threshold from a calibration set.

    Args:
        cal_probs: Probabilities on the calibration set ``(n, K)`` produced by
            *any* base predictor.
        cal_labels: True labels on the calibration set ``(n,)``.
        alpha: Target miscoverage level (e.g. ``0.1`` for 90% coverage).

    Returns:
        A :class:`ConformalCalibrator` that can be applied to fresh inputs.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must lie in (0, 1).")

    n = cal_probs.shape[0]
    p_true = cal_probs[torch.arange(n), cal_labels]
    scores = 1.0 - p_true
    # Finite-sample correction: take the ceil((n+1)*(1-alpha))-th order
    # statistic of the calibration scores. clamp avoids issues for tiny n.
    rank = int(np.ceil((n + 1) * (1 - alpha)))
    rank = min(max(rank, 1), n)
    qhat = float(torch.sort(scores).values[rank - 1].item())
    return ConformalCalibrator(qhat=qhat, alpha=alpha, n_calibration=n)


@dataclass
class ConformalReport:
    """Evaluation metrics for a fitted conformal predictor.

    Attributes:
        coverage: Empirical marginal coverage on the test set.
        average_set_size: Mean prediction-set cardinality on the test set.
        set_size_histogram: Counts of prediction sets of each size from 0..K.
    """

    coverage: float
    average_set_size: float
    set_size_histogram: torch.Tensor


def evaluate_conformal(
    calibrator: ConformalCalibrator,
    test_probs: torch.Tensor,
    test_labels: torch.Tensor,
) -> ConformalReport:
    """Score a fitted conformal calibrator on a test split.

    Args:
        calibrator: A fitted :class:`ConformalCalibrator`.
        test_probs: Test-set probabilities ``(N, K)``.
        test_labels: Test labels ``(N,)``.

    Returns:
        A :class:`ConformalReport` summarising coverage and efficiency.
    """
    sets = calibrator.predict_sets(test_probs)
    n, k = sets.shape
    covered = sets[torch.arange(n), test_labels].float().mean().item()
    sizes = sets.sum(dim=-1)
    avg_size = sizes.float().mean().item()
    hist = torch.bincount(sizes, minlength=k + 1)
    return ConformalReport(
        coverage=float(covered),
        average_set_size=float(avg_size),
        set_size_histogram=hist,
    )
