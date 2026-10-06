"""Device selection for training. Prefer MPS on Apple Silicon; never require CUDA."""

from __future__ import annotations

from typing import Any

import torch


def select_device(requested_device: str | torch.device | None = "auto") -> torch.device:
    """Select a torch device.

    ``auto`` tries CUDA on NVIDIA GPUs first, then Apple Metal, then CPU.
    """
    if isinstance(requested_device, torch.device):
        return requested_device
    normalized_name = (requested_device or "auto").strip().lower()
    if normalized_name in {"auto", ""}:
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized_name == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        raise RuntimeError("config requested cuda but torch.cuda.is_available() is false")
    if normalized_name == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if normalized_name == "cpu":
        return torch.device("cpu")
    raise ValueError(f"unknown device {requested_device!r}; use auto|cuda|mps|cpu")


def move_batch_to_device(batch: dict[str, Any], target_device: torch.device) -> dict[str, Any]:
    """Move the tensor values in a batch dict onto ``device``; leave other values untouched."""
    moved: dict[str, Any] = {}
    for batch_key, batch_value in batch.items():
        if isinstance(batch_value, torch.Tensor):
            moved[batch_key] = batch_value.to(target_device)
        else:
            moved[batch_key] = batch_value
    return moved
