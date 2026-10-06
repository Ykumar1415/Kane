"""Kane model package requiring torch, while keeping ``import kane`` CPU-light."""

from __future__ import annotations

try:
    import torch as _torch  # noqa: F401
except ImportError as e:  # pragma: no cover
    raise ImportError(
        "kane.model requires PyTorch. Install torch to use the network "
        "(e.g. pip install torch). Core `import kane` stays available without torch."
    ) from e

from .config import DEV_ARCH, FULL_TEXT_ARCH, TowerConfig
from .confidence import temperature_for_count, certainty
from .kane import ContextOverflowError, DecisionModel, DecisionOutput

__all__ = [
    "TowerConfig",
    "DecisionModel",
    "DecisionOutput",
    "DEV_ARCH",
    "FULL_TEXT_ARCH",
    "ContextOverflowError",
    "certainty",
    "temperature_for_count",
]
