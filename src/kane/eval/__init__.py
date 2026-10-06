"""Evaluation helpers for Kane covering certainty, early exits, calibration, and smoke metrics.

Pure numpy/stdlib, so torch is not required. Import as::

    from kane.eval import (
        certainty,
        exit_permitted,
        binned_calibration_error,
        batch_metrics,
        smoke_metrics,
    )
"""

from __future__ import annotations

from kane.eval.metrics import (
    certainty,
    exit_permitted,
    smoke_metrics,
    batch_metrics,
    binned_calibration_error,
)

__all__ = [
    "certainty",
    "exit_permitted",
    "binned_calibration_error",
    "batch_metrics",
    "smoke_metrics",
]
