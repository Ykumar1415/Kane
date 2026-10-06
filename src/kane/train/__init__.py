"""Training helpers. Torch is imported lazily, only when a training symbol is used."""

from __future__ import annotations

_EXPORTS = {
    "binary_objective",
    "simplex_objective",
    "ordinal_objective",
    "isotonic_penalty",
    "rank_probability_score",
    "run_train_step",
    "fit_primitive_temperatures",
    "fit_exit_thresholds",
    "select_device",
    "move_batch_to_device",
}

__all__ = sorted(_EXPORTS)


def __getattr__(name: str):
    if name not in _EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    try:
        import torch  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "kane.train requires PyTorch. Install the train extra."
        ) from exc
    from kane.train.calibration import fit_exit_thresholds, fit_primitive_temperatures
    from kane.train.device import move_batch_to_device, select_device
    from kane.train.losses import (
        binary_objective,
        isotonic_penalty,
        ordinal_objective,
        rank_probability_score,
        simplex_objective,
    )
    from kane.train.step import run_train_step

    values = {
        "binary_objective": binary_objective,
        "simplex_objective": simplex_objective,
        "ordinal_objective": ordinal_objective,
        "isotonic_penalty": isotonic_penalty,
        "rank_probability_score": rank_probability_score,
        "run_train_step": run_train_step,
        "fit_primitive_temperatures": fit_primitive_temperatures,
        "fit_exit_thresholds": fit_exit_thresholds,
        "select_device": select_device,
        "move_batch_to_device": move_batch_to_device,
    }
    return values[name]
