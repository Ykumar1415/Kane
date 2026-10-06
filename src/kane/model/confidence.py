"""Helpers for certainty C(q) and cardinality-dependent temperatures."""

from __future__ import annotations

import torch
from torch import Tensor


def certainty(
    probs: Tensor,
    epsilon: float = 1e-8,
    *,
    support_size: int | Tensor | None = None,
    support_mask: Tensor | None = None,
) -> Tensor:
    """Compute C(q) = (k * max(q) - 1) / (k - 1) for a simplex with k >= 2.

    Args:
        probs: Probabilities ``[..., K]`` whose final dimension is the simplex,
            possibly with padding.
        support_size: True option or level count. Prefer this or
            ``support_mask`` over the padded width so padding is excluded.
        support_mask: Boolean ``[..., K]`` mask where True marks a real option.
            ``support_size`` is derived from ``support_mask.sum(-1)`` when omitted.

    Returns:
        Confidence values ``[...]`` in ``[0, 1]``.
    """
    if support_mask is not None:
        support = support_mask.sum(dim=-1).to(dtype=probs.dtype).clamp(min=2.0)
        masked_probs = probs.masked_fill(~support_mask, -1.0e4)
        peak = masked_probs.max(dim=-1).values
        return ((support * peak - 1.0) / (support - 1.0)).clamp(0.0, 1.0)

    if support_size is None:
        cardinality: int | Tensor = probs.size(-1)
    else:
        cardinality = support_size

    if isinstance(cardinality, int):
        if cardinality < 2:
            raise ValueError(f"confidence requires k >= 2, got k={cardinality}")
        peak = probs[..., :cardinality].max(dim=-1).values
        return ((cardinality * peak - 1.0) / (cardinality - 1.0)).clamp(0.0, 1.0)

    # support_size is a tensor with one true cardinality per row.
    support_tensor = cardinality.to(dtype=probs.dtype).clamp(min=2.0)
    # Derive a shared-width mask when support_size varies by row.
    padded_width = probs.size(-1)
    positions = torch.arange(padded_width, device=probs.device).expand(*probs.shape)
    derived_mask = positions < support_tensor.unsqueeze(-1)
    masked_probs = probs.masked_fill(~derived_mask, -1.0e4)
    peak = masked_probs.max(dim=-1).values
    return ((support_tensor * peak - 1.0) / (support_tensor - 1.0)).clamp(0.0, 1.0)


def temperature_for_count(
    intercept: Tensor | float,
    slope: Tensor | float,
    support_size: int | Tensor,
) -> Tensor:
    """Compute T(type, k) = softplus(a + b log k) for the support size."""
    if isinstance(support_size, int):
        log_count = torch.log(torch.tensor(float(support_size), dtype=torch.float32))
        if isinstance(intercept, Tensor):
            log_count = log_count.to(device=intercept.device, dtype=intercept.dtype)
    else:
        log_count = torch.log(support_size.float().clamp(min=1.0))
        if isinstance(intercept, Tensor):
            log_count = log_count.to(device=intercept.device, dtype=intercept.dtype if intercept.dtype.is_floating_point else torch.float32)
    intercept_tensor = intercept if isinstance(intercept, Tensor) else torch.tensor(float(intercept))
    slope_tensor = slope if isinstance(slope, Tensor) else torch.tensor(float(slope), device=intercept_tensor.device, dtype=intercept_tensor.dtype)
    if isinstance(intercept, Tensor):
        intercept_tensor = intercept
        slope_tensor = slope if isinstance(slope, Tensor) else torch.tensor(float(slope), device=intercept.device, dtype=intercept.dtype)
    return torch.nn.functional.softplus(intercept_tensor + slope_tensor * log_count)
