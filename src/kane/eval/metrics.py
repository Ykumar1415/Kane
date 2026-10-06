"""Certainty, early-exit gating, ECE, and in-memory smoke metrics.

The formulas follow docs/architecture.md (Confidence, Early exit) and
docs/training.md (ECE release checks). No dataset downloads or GPU are needed.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

# ---------------------------------------------------------------------------
# Certainty
# ---------------------------------------------------------------------------


def certainty(clipped_probability: Sequence[float]) -> float:
    """Compute confidence for a simplex with ``k >= 2`` support points.

    .. math::

        C(q) = \\frac{k \\cdot \\max_i q_i - 1}{k - 1}

    For a simplex, ``max q ∈ [1/k, 1]``; a uniform distribution maps to 0
    and a point mass maps to 1. Noul has no confidence field, so do not pass
    a scalar yes-probability to this function.
    """
    support_size = len(clipped_probability)
    if support_size < 2:
        raise ValueError(f"confidence requires simplex with k>=2, got k={support_size}")
    peak_mass = max(float(value) for value in clipped_probability)
    return (support_size * peak_mass - 1.0) / (support_size - 1.0)


# ---------------------------------------------------------------------------
# Early-exit gate
# ---------------------------------------------------------------------------


def exit_permitted(
    confidence_values: Sequence[float],
    threshold: float | Sequence[float] | Mapping[Any, float] | None = None,
    *,
    threshold_values: float | Sequence[float] | Mapping[Any, float] | None = None,
    question_kinds: Sequence[Any] | None = None,
) -> bool:
    """Return True only when every question clears its ``τ(type, k)``.

    Later encoder blocks are skipped only if **every** choice/score confidence
    meets its threshold. A single interior question prevents exit for the
    entire request (architecture.md).

    Parameters
    ----------
    confidence_values
        Previously computed per-question ``C(q)`` values. The caller omits
        noul because it has no ``C``.
    threshold, threshold_values
        Scalar, parallel sequence, or mapping keyed by ``question_kinds``.
        Supply exactly one of ``threshold`` or ``threshold_values``; the latter
        is an alias.
    question_kinds
        Optional keys for a mapping supplied as ``threshold`` or
        ``threshold_values``.
    """
    if threshold is not None and threshold_values is not None:
        raise ValueError("pass only one of tau or thresholds")
    if threshold is None and threshold_values is None:
        raise ValueError("tau (or thresholds) is required")
    resolved_threshold = threshold_values if threshold_values is not None else threshold
    assert resolved_threshold is not None

    if not confidence_values:
        return True

    resolved = expand_thresholds(len(confidence_values), resolved_threshold, question_kinds)
    return all(float(c) >= float(target) for c, target in zip(confidence_values, resolved))


def expand_thresholds(
    count: int,
    resolved_threshold: float | Sequence[float] | Mapping[Any, float],
    question_kinds: Sequence[Any] | None,
) -> list[float]:
    if isinstance(resolved_threshold, Mapping):
        if question_kinds is None:
            raise ValueError("types required when tau/thresholds is a mapping")
        if len(question_kinds) != count:
            raise ValueError(
                f"types length {len(question_kinds)} != confidences length {count}"
            )
        return [float(resolved_threshold[target]) for target in question_kinds]
    if isinstance(resolved_threshold, (int, float)):
        return [float(resolved_threshold)] * count
    seq = list(resolved_threshold)
    if len(seq) != count:
        raise ValueError(
            f"thresholds length {len(seq)} != confidences length {count}"
        )
    return [float(target) for target in seq]


# ---------------------------------------------------------------------------
# Binned ECE (Naeini et al.)
# ---------------------------------------------------------------------------


def binned_calibration_error(
    confidence_values: Sequence[float],
    correctness: Sequence[float],
    *,
    bin_count: int = 10,
) -> float:
    """Compute binned expected calibration error (Naeini et al.).

    Predicted probabilities are split into ``bin_count`` equal-width bins on
    ``[0, 1]``, and the result is

    .. math::

        \\mathrm{ECE} = \\sum_m \\frac{|B_m|}{n}\\,|\\mathrm{acc}(B_m) - \\mathrm{conf}(B_m)|

    where ``acc`` is mean outcome and ``conf`` is mean predicted probability
    in bin ``m``. Empty bins contribute zero.

    ``confidence_values`` and ``correctness`` are parallel sequences in
    ``[0, 1]`` containing predicted probabilities and binary or soft outcomes.
    No dataset download is required.
    """
    if bin_count < 1:
        raise ValueError(f"n_bins must be >= 1, got {bin_count}")
    if len(confidence_values) != len(correctness):
        raise ValueError(
            f"probs length {len(confidence_values)} != outcomes length {len(correctness)}"
        )
    count = len(confidence_values)
    if count == 0:
        return 0.0

    # Use equal-width bins on [0, 1], with 1.0 included in the final bin.
    probability_sums = [0.0] * bin_count
    outcome_sums = [0.0] * bin_count
    bin_sizes = [0] * bin_count

    for predicted, outcome in zip(confidence_values, correctness):
        probability_value = float(predicted)
        outcome_value = float(outcome)
        if probability_value < 0.0 or probability_value > 1.0:
            raise ValueError(f"probability out of [0, 1]: {probability_value}")
        bin_index = min(bin_count - 1, int(probability_value * bin_count))
        probability_sums[bin_index] += probability_value
        outcome_sums[bin_index] += outcome_value
        bin_sizes[bin_index] += 1

    error = 0.0
    for bin_index in range(bin_count):
        bin_size = bin_sizes[bin_index]
        if bin_size == 0:
            continue
        mean_confidence = probability_sums[bin_index] / bin_size
        mean_accuracy = outcome_sums[bin_index] / bin_size
        error += (bin_size / count) * abs(mean_accuracy - mean_confidence)
    return error


# ---------------------------------------------------------------------------
# In-memory smoke and batch metrics
# ---------------------------------------------------------------------------


def batch_metrics(
    prediction_rows: Sequence[float] | Sequence[Sequence[float]],
    target_rows: Sequence[float] | Sequence[Sequence[float]],
    *,
    bin_count: int = 10,
) -> dict[str, float]:
    """Build an in-memory metrics dictionary with ``brier``, ``logloss``, and ``ece``.

    Inputs may be binary one-dimensional vectors or multiclass rows containing
    a simplex and a target distribution or one-hot encoding. Runs without a GPU,
    so tiny fixtures are sufficient for smoke tests.
    """
    predicted_rows, target_rows = coerce_rows(prediction_rows, target_rows)
    brier_value = mean_brier(predicted_rows, target_rows)
    logloss_value = mean_logloss(predicted_rows, target_rows)

    # For scalar-confidence ECE, binary rows use p(yes); multiclass rows compare
    # maximum probability with correctness from hard argmax agreement.
    if len(predicted_rows[0]) == 1:
        confidence_values = [row_values[0] for row_values in predicted_rows]
        correctness = [row_values[0] for row_values in target_rows]
    else:
        confidence_values = [max(row_values) for row_values in predicted_rows]
        correctness = [
            1.0 if argmax_index(predicted) == argmax_index(target) else 0.0
            for predicted, target in zip(predicted_rows, target_rows)
        ]

    error = binned_calibration_error(confidence_values, correctness, bin_count=bin_count)
    return {"brier": brier_value, "logloss": logloss_value, "ece": error}


def smoke_metrics(
    prediction_rows: Sequence[float] | Sequence[Sequence[float]],
    target_rows: Sequence[float] | Sequence[Sequence[float]],
    *,
    bin_count: int = 10,
) -> dict[str, float]:
    """Alias for :func:`batch_metrics` for tiny in-memory smoke checks."""
    return batch_metrics(prediction_rows, target_rows, bin_count=bin_count)


def coerce_rows(
    prediction_rows: Sequence[float] | Sequence[Sequence[float]],
    target_rows: Sequence[float] | Sequence[Sequence[float]],
) -> tuple[list[list[float]], list[list[float]]]:
    if len(prediction_rows) != len(target_rows):
        raise ValueError(
            f"predictions length {len(prediction_rows)} != targets length {len(target_rows)}"
        )
    if len(prediction_rows) == 0:
        raise ValueError("predictions/targets must be non-empty")

    predicted_rows = [coerce_row(value) for value in prediction_rows]
    target_rows = [coerce_row(value) for value in target_rows]
    widths = {len(r) for r in predicted_rows} | {len(r) for r in target_rows}
    if len(widths) != 1:
        raise ValueError(f"inconsistent row widths: {sorted(widths)}")
    return predicted_rows, target_rows


def coerce_row(value: float | Sequence[float]) -> list[float]:
    if isinstance(value, (int, float)):
        return [float(value)]
    return [float(candidate) for candidate in value]


def argmax_index(row_values: Sequence[float]) -> int:
    best_index = 0
    best_value = float(row_values[0])
    for index, candidate in enumerate(row_values):
        fv = float(candidate)
        if fv > best_value:
            best_value = fv
            best_index = index
    return best_index


def mean_brier(
    predicted_rows: list[list[float]], target_rows: list[list[float]]
) -> float:
    count = len(predicted_rows)
    total = 0.0
    for predicted, target in zip(predicted_rows, target_rows):
        total += sum((predicted_mass - target_mass) ** 2 for predicted_mass, target_mass in zip(predicted, target))
    return total / count


def mean_logloss(
    predicted_rows: list[list[float]],
    target_rows: list[list[float]],
    *,
    epsilon: float = 1e-12,
) -> float:
    count = len(predicted_rows)
    total = 0.0
    for predicted, target in zip(predicted_rows, target_rows):
        if len(predicted) == 1:
            clipped_probability = min(1.0 - epsilon, max(epsilon, predicted[0]))
            outcome = target[0]
            total += -(outcome * math.log(clipped_probability) + (1.0 - outcome) * math.log(1.0 - clipped_probability))
        else:
            for predicted_mass, target_mass in zip(predicted, target):
                if target_mass == 0.0:
                    continue
                clipped_probability = min(1.0 - epsilon, max(epsilon, predicted_mass))
                total += -target_mass * math.log(clipped_probability)
    return total / count
