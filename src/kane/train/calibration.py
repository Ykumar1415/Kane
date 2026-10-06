"""Fit a scalar temperature on the calibration split after training.

The map is softmax(log q / T), fitted on probabilities the training
batches never saw. a and b of T(type, k) keep their initialized values
until a later fit replaces them; the checkpoint records this scalar.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
from torch import Tensor


TEMPERATURE_GRID = (0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0)


def mean_nll(probabilities: Tensor, target_distribution: Tensor, temp_value: float) -> float:
    log_probabilities = torch.log(probabilities.clamp(min=1e-8))
    scaled_probabilities = torch.softmax(log_probabilities / temp_value, dim=-1)
    return float(-(target_distribution * torch.log(scaled_probabilities.clamp(min=1e-8))).sum(dim=-1).mean())


def fit_scalar_temperature(
    probabilities: Sequence[Sequence[float]] | Tensor,
    target_distribution: Sequence[Sequence[float]] | Tensor,
) -> float:
    """Return the temperature from the grid with the lowest negative log likelihood."""
    predicted = torch.as_tensor(probabilities, dtype=torch.float32)
    target = torch.as_tensor(target_distribution, dtype=torch.float32)
    if predicted.ndim == 1:
        predicted = torch.stack([predicted, 1.0 - predicted], dim=-1)
        target = torch.stack([target, 1.0 - target], dim=-1)
    best_temperature = 1.0
    best_loss = math.inf
    for temp_value in TEMPERATURE_GRID:
        nll_value = mean_nll(predicted, target, temp_value)
        if nll_value < best_loss:
            best_loss = nll_value
            best_temperature = float(temp_value)
    return best_temperature


def fit_primitive_temperatures(
    groups: dict[str, tuple[Tensor, Tensor]],
) -> dict[str, float]:
    """Fit one scalar T per primitive from calibration probabilities.

    ``groups`` maps ``noul`` / ``choice`` / ``score`` to ``(probs, target)``.
    Groups with no entries are skipped.
    """
    fitted: dict[str, float] = {}
    for primitive_name, (probabilities, target_distribution) in groups.items():
        if probabilities.numel() == 0:
            continue
        if primitive_name == "noul":
            fitted[primitive_name] = fit_scalar_temperature(
                probabilities.reshape(-1), target_distribution.reshape(-1)
            )
        else:
            fitted[primitive_name] = fit_scalar_temperature(
                probabilities.reshape(-1, probabilities.size(-1)),
                target_distribution.reshape(-1, target_distribution.size(-1)),
            )
    return fitted


def fit_cardinality_parameters(
    network: torch.nn.Module,
    batch: dict,
    *,
    step_count: int = 30,
    learning_rate: float = 0.05,
) -> dict[str, float]:
    """Fit a and b of T(type, k) = softplus(a + b log k) on a calibration batch.

    All other parameters stay frozen during these steps, then are restored.
    The loss is log loss on the simplex returned by the head, so only the
    temperature parameters move.
    """
    from kane.train.losses import simplex_objective, ordinal_objective

    parameter_names = ("choice_temp_a", "choice_temp_b", "score_temp_a", "score_temp_b")
    trainable_parameters: list[Tensor] = []
    for head_module in (getattr(network, "decision_heads", None), getattr(network, "early_decision_heads", None)):
        if head_module is None:
            continue
        for primitive_name in parameter_names:
            parameter = getattr(head_module, primitive_name, None)
            if isinstance(parameter, torch.nn.Parameter):
                trainable_parameters.append(parameter)
    if not trainable_parameters:
        return {}
    frozen_parameters: list[Tensor] = []
    trainable_ids = {id(p) for p in trainable_parameters}
    for parameter in network.parameters():
        if id(parameter) not in trainable_ids and parameter.requires_grad:
            parameter.requires_grad_(False)
            frozen_parameters.append(parameter)
    optimizer = torch.optim.Adam(trainable_parameters, lr=learning_rate)
    was_training = network.training
    network.train()
    for _ in range(step_count):
        optimizer.zero_grad(set_to_none=True)
        model_output = network(
            batch["input_ids"],
            token_mask=batch.get("attention_mask"),
            binary_queries=batch.get("noul_queries"),
            binary_count=batch.get("noul_count"),
            option_vectors=batch.get("choice_options"),
            option_mask=batch.get("choice_mask"),
            ordinal_queries=batch.get("score_queries"),
            ordinal_count=batch.get("score_count"),
            level_counts=batch.get("score_n_levels"),
            encoder_states=batch.get("inputs_embeds"),
            run_all_blocks=True,
            allow_early_exit=False,
        )
        nll_value = torch.zeros((), device=batch["input_ids"].device)
        if model_output.noul is not None and "noul_target" in batch:
            predicted = model_output.noul.clamp(1e-6, 1 - 1e-6)
            target = batch["noul_target"]
            nll_value = nll_value + (-(target * torch.log(predicted) + (1 - target) * torch.log(1 - predicted))).mean()
        if model_output.choice is not None and "choice_target" in batch:
            nll_value = nll_value + simplex_objective(model_output.choice.reshape(-1, model_output.choice.size(-1)), batch["choice_target"].reshape(-1, batch["choice_target"].size(-1)))
        if model_output.score is not None and "score_target" in batch:
            nll_value = nll_value + ordinal_objective(
                model_output.score.reshape(-1, model_output.score.size(-1)),
                batch["score_target"].reshape(-1, batch["score_target"].size(-1)),
                lower_gate=None,
            )
        if nll_value.requires_grad:
            nll_value.backward()
            optimizer.step()
    if was_training:
        network.train()
    else:
        network.eval()
    for parameter in frozen_parameters:
        parameter.requires_grad_(True)
    decision_heads = network.decision_heads
    return {
        "a_choice": float(decision_heads.choice_temp_a.detach()),
        "b_choice": float(decision_heads.choice_temp_b.detach()),
        "a_score": float(decision_heads.score_temp_a.detach()),
        "b_score": float(decision_heads.score_temp_b.detach()),
    }


def fit_exit_thresholds(*_args: object, **_kwargs: object) -> None:
    """τ is still picked by matching calibration ECE. Not fitted in this version."""
    raise NotImplementedError(
        "fit_exit_thresholds needs paired early-exit and full-stack answers "
        "on the calibration split."
    )
