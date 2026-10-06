"""One training step for smoke tests and unit tests."""

from __future__ import annotations

import random
from typing import Any

import torch
from torch import Tensor
from torch.optim import Optimizer

from kane.model import DecisionModel
from kane.train.device import move_batch_to_device, select_device
from kane.train.losses import simplex_objective, isotonic_penalty, binary_objective, ordinal_objective


def run_train_step(
    network: DecisionModel,
    batch: dict[str, Any],
    optimizer: Optimizer,
    *,
    use_isotonic: bool = False,
    allow_tiny_isotonic_batch: bool = True,
    run_all_blocks: bool = True,
    stop_after_first: bool | None = None,
    early_stop_probability: float = 0.0,
    device: str | torch.device | None = None,
    random_source: random.Random | None = None,
    clip_norm: float = 1.0,
) -> dict[str, float]:
    """Run one forward, backward, and optimizer step.

    Expected ``batch`` keys (all optional except ``input_ids``):

    - ``input_ids``: ``[B, N]``
    - ``attention_mask``: ``[B, N]``
    - ``noul_queries`` / ``noul_count`` / ``noul_target`` (π in [0,1], ``[B, Qn]``)
    - ``choice_options`` ``[B, Qc, K, D]``, ``choice_mask``, ``choice_target`` simplex
    - ``score_queries`` / ``score_count`` / ``score_n_levels`` / ``score_target``

    Early-head training: with probability ``early_stop_probability`` (or when
    ``stop_after_first=True``) the step halts after block 1 and applies the proper
    score loss to the early head. Serve-time τ is **not** the training coin.
    """
    target_device = select_device(device) if device is not None else (
        batch["input_ids"].device
        if isinstance(batch.get("input_ids"), Tensor)
        else select_device("auto")
    )
    network.to(target_device)
    batch = move_batch_to_device(batch, target_device)

    network.train()
    optimizer.zero_grad(set_to_none=True)

    early_coin = False
    if stop_after_first is True:
        early_coin = True
    elif stop_after_first is False:
        early_coin = False
    elif early_stop_probability > 0.0:
        random_source = random_source or random
        early_coin = random_source.random() < float(early_stop_probability)

    token_ids: Tensor = batch["input_ids"]
    model_output = network(
        token_ids,
        token_mask=batch.get("attention_mask"),
        binary_queries=batch.get("noul_queries"),
        binary_count=batch.get("noul_count"),
        option_vectors=batch.get("choice_options"),
        option_mask=batch.get("choice_mask"),
        ordinal_queries=batch.get("score_queries"),
        ordinal_count=batch.get("score_count"),
        level_counts=batch.get("score_n_levels"),
        image_patches=batch.get("vision_patches"),
        encoder_states=batch.get("inputs_embeds"),
        stop_after_first=early_coin,
        run_all_blocks=(not early_coin) and run_all_blocks,
        allow_early_exit=False,  # the serving τ is not the training coin
    )

    objective = torch.zeros((), device=token_ids.device)
    metrics: dict[str, float] = {}

    if model_output.noul is not None and "noul_target" in batch:
        binary_term = binary_objective(model_output.noul, batch["noul_target"])
        objective = objective + binary_term
        metrics["noul"] = float(binary_term.detach())

    if model_output.choice is not None and "choice_target" in batch:
        predicted = model_output.choice
        target = batch["choice_target"]
        option_valid = batch.get("choice_mask")
        if predicted.dim() == 4:
            predicted = predicted.reshape(-1, predicted.size(-1))
            target = target.reshape(-1, target.size(-1))
            if option_valid is not None:
                option_valid = option_valid.reshape(-1, option_valid.size(-1))
        elif predicted.dim() == 3:
            predicted = predicted.reshape(-1, predicted.size(-1))
            target = target.reshape(-1, target.size(-1))
            if option_valid is not None:
                option_valid = option_valid.reshape(-1, option_valid.size(-1))
        # When a pad mask is present, compute loss only on real options.
        if option_valid is not None:
            predicted = predicted.masked_fill(~option_valid, 0.0)
            target = target.masked_fill(~option_valid, 0.0)
            # Renormalize the remaining mass over real options to keep a proper simplex.
            predicted_total = predicted.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            target_total = target.sum(dim=-1, keepdim=True).clamp(min=1e-8)
            predicted = predicted / predicted_total
            target = target / target_total
        simplex_term = simplex_objective(predicted, target)
        objective = objective + simplex_term
        metrics["choice"] = float(simplex_term.detach())

    if model_output.score is not None and "score_target" in batch:
        predicted = model_output.score
        target = batch["score_target"]
        lower_gate = model_output.lower_gate
        if predicted.dim() == 3:
            predicted = predicted.reshape(-1, predicted.size(-1))
            target = target.reshape(-1, target.size(-1))
            if lower_gate is not None:
                lower_gate = lower_gate.reshape(-1)
        ordinal_term = ordinal_objective(predicted, target, lower_gate=lower_gate)
        objective = objective + ordinal_term
        metrics["score"] = float(ordinal_term.detach())

    if use_isotonic and model_output.noul is not None and "noul_target" in batch:
        isotonic_term = isotonic_penalty(
            model_output.noul,
            batch["noul_target"],
            allow_small_batch=allow_tiny_isotonic_batch,
        )
        objective = objective + isotonic_term
        metrics["isotonic"] = float(isotonic_term.detach())

    if not objective.requires_grad:
        if model_output.noul is not None:
            objective = model_output.noul.sum() * 0.0
        elif model_output.choice is not None:
            objective = model_output.choice.sum() * 0.0
        elif model_output.score is not None:
            objective = model_output.score.sum() * 0.0
        else:
            objective = next(network.parameters()).sum() * 0.0

    objective.backward()
    # MPS can rarely emit non-finite grads; skip the step rather than corrupt the weights.
    gradients_finite = True
    for parameter in network.parameters():
        if parameter.grad is not None and not torch.isfinite(parameter.grad).all():
            gradients_finite = False
            break
    if not gradients_finite or not torch.isfinite(objective):
        optimizer.zero_grad(set_to_none=True)
        metrics["loss"] = float("nan") if not torch.isfinite(objective) else float(objective.detach())
        metrics["skipped_nonfinite"] = 1.0
        metrics["early"] = 1.0 if early_coin else 0.0
        metrics["blocks_run"] = float(model_output.blocks_executed)
        return metrics

    if clip_norm and clip_norm > 0:
        torch.nn.utils.clip_grad_norm_(network.parameters(), float(clip_norm))
    optimizer.step()

    metrics["loss"] = float(objective.detach())
    metrics["early"] = 1.0 if early_coin else 0.0
    metrics["blocks_run"] = float(model_output.blocks_executed)
    return metrics
