"""Confidence readout for choice and score answers.

``certainty`` from ``kane.eval.metrics`` is the single stdlib source of truth.
The torch tensor form of C(q) lives only in ``kane.model.confidence``.
"""

from __future__ import annotations

from kane.eval.metrics import certainty

__all__ = ["certainty"]
