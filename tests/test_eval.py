"""Smoke tests for kane.eval confidence, early exits, and ECE without Hugging Face or a GPU."""

from __future__ import annotations

import math

import pytest

from kane.eval import (
    certainty,
    exit_permitted,
    smoke_metrics,
    batch_metrics,
    binned_calibration_error,
)


# --- Certainty checks -------------------------------------------------------


def test_check_confidence_uniform_is_zero():
    simplex = [0.25, 0.25, 0.25, 0.25]
    assert certainty(simplex) == pytest.approx(0.0)


def test_check_confidence_point_mass_is_one():
    simplex = [1.0, 0.0, 0.0, 0.0]
    assert certainty(simplex) == pytest.approx(1.0)


def test_check_confidence_k4_max096():
    # architecture.md example with max q = 0.96 gives C = 0.947.
    simplex = [0.96, 0.02, 0.01, 0.01]
    expected_value = (4 * 0.96 - 1) / 3
    assert expected_value == pytest.approx(0.947, rel=1e-3)
    assert certainty(simplex) == pytest.approx(expected_value)
    assert certainty(simplex) == pytest.approx(0.947, rel=1e-3)


def test_check_confidence_rejects_scalar_noul():
    with pytest.raises(ValueError, match="k>=2"):
        certainty([0.97])


# --- Early-exit checks ------------------------------------------------------


def test_check_early_exit_one_interior_blocks():
    # Three confident values and one interior value keep the entire request on the stack.
    confidence_values = [0.95, 0.92, 0.30, 0.88]  # Index 2 remains interior.
    threshold = 0.80
    assert exit_permitted(confidence_values, threshold=threshold) is False


def test_check_early_exit_all_clear():
    confidence_values = [0.95, 0.92, 0.88, 0.91]
    assert exit_permitted(confidence_values, threshold=0.80) is True


def test_check_early_exit_per_question_tau():
    confidence_values = [0.95, 0.70]
    # The second value passes its lower tau but would fail a shared 0.80 threshold.
    assert exit_permitted(confidence_values, threshold=[0.90, 0.65]) is True
    assert exit_permitted(confidence_values, threshold=0.80) is False


# --- Expected calibration error ---------------------------------------------


def test_check_ece_finite_on_tiny_fixture():
    probabilities = [0.1, 0.3, 0.6, 0.9, 0.85, 0.2]
    outcomes = [0.0, 0.0, 1.0, 1.0, 1.0, 0.0]
    error = binned_calibration_error(probabilities, outcomes, bin_count=5)
    assert math.isfinite(error)
    assert error >= 0.0


def test_check_ece_perfect_calibration_near_zero():
    # Matching probabilities and outcomes in separate bins give ECE close to zero.
    probabilities = [0.0, 1.0, 0.0, 1.0]
    outcomes = [0.0, 1.0, 0.0, 1.0]
    error = binned_calibration_error(probabilities, outcomes, bin_count=2)
    assert error == pytest.approx(0.0)


# --- Batch smoke checks -----------------------------------------------------


def test_check_evaluate_batch_smoke_metrics():
    predictions = [0.1, 0.8, 0.7, 0.2]
    targets = [0.0, 1.0, 1.0, 0.0]
    metrics = batch_metrics(predictions, targets)
    assert set(metrics) >= {"brier", "logloss", "ece"}
    assert math.isfinite(metrics["brier"])
    assert math.isfinite(metrics["logloss"])
    assert math.isfinite(metrics["ece"])
    assert metrics["brier"] >= 0.0
    assert metrics["logloss"] >= 0.0
    assert metrics["ece"] >= 0.0


def test_check_eval_smoke_alias():
    predictions = [[0.9, 0.05, 0.05], [0.2, 0.5, 0.3]]
    targets = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    first = batch_metrics(predictions, targets)
    second = smoke_metrics(predictions, targets)
    assert first == second
