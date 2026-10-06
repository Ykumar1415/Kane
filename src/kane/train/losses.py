"""Proper scoring losses for the Kane primitives."""

from __future__ import annotations

import torch
from torch import Tensor


def binary_objective(predicted: Tensor, target: Tensor) -> Tensor:
    """Binary noul objective: log loss plus Brier score.

    L = -(π log q + (1-π) log(1-q)) + (q - π)^2
    """
    predicted = predicted.clamp(1e-7, 1.0 - 1e-7)
    target = target.to(dtype=predicted.dtype)
    log_term = -(target * torch.log(predicted) + (1.0 - target) * torch.log(1.0 - predicted))
    brier_term = (predicted - target) ** 2
    return (log_term + brier_term).mean()


def simplex_objective(predicted: Tensor, target: Tensor) -> Tensor:
    """Simplex objective: log loss plus Brier score.

    L = -Σ π_j log q_j + ||q - π||_2^2
    """
    predicted = predicted.clamp(min=1e-7)
    target = target.to(dtype=predicted.dtype)
    log_term = -(target * torch.log(predicted)).sum(dim=-1)
    brier_term = ((predicted - target) ** 2).sum(dim=-1)
    return (log_term + brier_term).mean()


def unimodal_rows(target: Tensor, tol: float = 1e-6) -> Tensor:
    """Return a bool mask [...] marking whether each simplex row is unimodal."""
    # Flatten the leading dimensions to [N, L]
    original_shape = target.shape[:-1]
    level_count = target.size(-1)
    flat_rows = target.reshape(-1, level_count)
    if level_count <= 2:
        return torch.ones(flat_rows.size(0), dtype=torch.bool, device=target.device).view(original_shape)

    differences = flat_rows[:, 1:] - flat_rows[:, :-1]  # [N, L-1]
    # Sign: +1 rising, -1 falling, 0 flat
    sign_sequence = torch.sign(differences)
    # Treat near-zero differences as flat
    sign_sequence = torch.where(differences.abs() < tol, torch.zeros_like(sign_sequence), sign_sequence)

    # Walk: skip zeros and allow at most one switch from non-negative to
    # non-positive (rise then fall). Pure monotone rows also pass.
    valid_rows = []
    for sign_row in sign_sequence:
        phase = 0  # 0=start/rising, 1=falling
        is_valid = True
        for sign in sign_row.tolist():
            if sign == 0:
                continue
            if phase == 0:
                if sign < 0:
                    phase = 1
            else:  # phase == 1 (falling)
                if sign > 0:
                    is_valid = False
                    break
        valid_rows.append(is_valid)
    return torch.tensor(valid_rows, device=target.device, dtype=torch.bool).view(original_shape)


def rank_probability_score(predicted: Tensor, target: Tensor) -> Tensor:
    """Ranked probability score: 1/(L-1) Σ_{i=0}^{L-2} (F_q(i) - F_π(i))^2."""
    level_count = predicted.size(-1)
    if level_count < 2:
        return torch.zeros(predicted.shape[:-1], device=predicted.device, dtype=predicted.dtype)
    predicted_cdf = predicted.cumsum(dim=-1)[..., :-1]
    target_cdf = target.cumsum(dim=-1)[..., :-1]
    return ((predicted_cdf - target_cdf) ** 2).sum(dim=-1) / (level_count - 1)


def gate_entropy(lower_gate: Tensor, epsilon: float = 1e-7) -> Tensor:
    """Binary entropy H(α) = -α log α - (1-α) log(1-α)."""
    left_block = lower_gate.clamp(epsilon, 1.0 - epsilon)
    return -(left_block * torch.log(left_block) + (1.0 - left_block) * torch.log(1.0 - left_block))


def ordinal_objective(
    predicted: Tensor,
    target: Tensor,
    lower_gate: Tensor | None = None,
    rps_weight: float = 1.0,
    entropy_weight: float = 0.01,
) -> Tensor:
    """Score objective: log + Brier + β·1_unimodal·RPS + γ H(α).

    RPS is applied only where π is unimodal.
    """
    predicted = predicted.clamp(min=1e-7)
    target = target.to(dtype=predicted.dtype)
    log_term = -(target * torch.log(predicted)).sum(dim=-1)
    brier_term = ((predicted - target) ** 2).sum(dim=-1)
    objective = log_term + brier_term

    unimodal_mask = unimodal_rows(target)
    rps_value = rank_probability_score(predicted, target)
    objective = objective + rps_weight * unimodal_mask.to(dtype=predicted.dtype) * rps_value

    if lower_gate is not None:
        objective = objective + entropy_weight * gate_entropy(lower_gate)

    return objective.mean()


def pava_isotonic(y: Tensor, w: Tensor | None = None) -> Tensor:
    """Pool-adjacent-violators isotonic regression (non-decreasing) for 1D ``y``.

    Assumes ``y`` is already sorted by the predictor.
    """
    sample_count = y.numel()
    if sample_count == 0:
        return y
    values = y.detach().float().tolist()
    weights = w.detach().float().tolist() if w is not None else [1.0] * sample_count

    # Each block stores (sum_wy, sum_w, start, end)
    pava_blocks: list[list[float]] = []
    for index in range(sample_count):
        pava_blocks.append([values[index] * weights[index], weights[index], float(index), float(index)])
        while len(pava_blocks) >= 2:
            left_block, right_block = pava_blocks[-2], pava_blocks[-1]
            left_mean = left_block[0] / left_block[1]
            right_mean = right_block[0] / right_block[1]
            if left_mean <= right_mean + 1e-12:
                break
            # Merge the two blocks
            merged_block = [left_block[0] + right_block[0], left_block[1] + right_block[1], left_block[2], right_block[3]]
            pava_blocks[-2:] = [merged_block]

    fitted = torch.empty(sample_count, dtype=torch.float32, device=y.device)
    for weighted_sum, weight_sum, block_start, block_end in pava_blocks:
        block_mean = weighted_sum / weight_sum
        fitted[int(block_start) : int(block_end) + 1] = block_mean
    return fitted.to(dtype=y.dtype)


def isotonic_penalty(
    predicted: Tensor,
    y: Tensor,
    *,
    min_batch_size: int = 64,
    allow_small_batch: bool = False,
) -> Tensor:
    """Positive part of the batch-mean Brier gap after isotonic recalibration.

    1. Fit an isotonic map from predicted probability → outcome (PAVA on sorted q).
    2. Detach the mapped predictions.
    3. residual = relu( mean((q-y)^2) - mean((q_iso-y)^2) ).

    The positive part wraps the **batch mean**, not individual rows.
    Prefer batch size ≥ 64; pass ``allow_small_batch=True`` for smoke tests.
    """
    flat_predictions = predicted.detach().reshape(-1).float()
    flat_outcomes = y.detach().reshape(-1).float()
    sample_count = flat_predictions.numel()
    if sample_count < min_batch_size and not allow_small_batch:
        raise ValueError(
            f"isotonic_penalty expects batch >= {min_batch_size}, got {sample_count}; "
            "pass allow_small_batch=True for smoke tests"
        )
    if sample_count == 0:
        return torch.zeros((), device=predicted.device, dtype=predicted.dtype)

    sort_order = torch.argsort(flat_predictions)
    sorted_predictions = flat_predictions[sort_order]
    sorted_outcomes = flat_outcomes[sort_order]
    isotonic_outcomes = pava_isotonic(sorted_outcomes)
    # Scatter the fitted values back to the original order
    isotonic_predictions = torch.empty_like(flat_predictions)
    isotonic_predictions[sort_order] = isotonic_outcomes
    isotonic_predictions = isotonic_predictions.clamp(0.0, 1.0)

    raw_brier = ((flat_predictions - flat_outcomes) ** 2).mean()
    isotonic_brier = ((isotonic_predictions - flat_outcomes) ** 2).mean()
    brier_gap = raw_brier - isotonic_brier
    # Positive part of the batch-mean gap; the detached map keeps PAVA out of the graph
    residual = torch.relu(brier_gap)
    # Re-attach to the q graph so the residual can train the head (the gap uses detached q_iso)
    # Training term: encourage lower Brier; use live q for raw Brier vs detached iso target
    live_predictions = predicted.reshape(-1).float()
    live_brier = ((live_predictions - flat_outcomes) ** 2).mean()
    # The residual value is the relu of the detached gap; gradient flows through live_brier only when the gap is positive
    return torch.relu(live_brier - isotonic_brier.detach())
