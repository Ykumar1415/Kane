"""Training-example schema, separate from the HTTP request surface.

Splits are assigned before any checkpoint is selected. Soft targets π are
annotator vote shares, and one-hot only when the label is certain.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Literal, Mapping, Sequence

PartitionName = Literal["train", "development", "calibration", "test"]
"""Canonical split names. Assigned before checkpoint selection."""

PARTITION_NAMES: frozenset[str] = frozenset(
    ("train", "development", "calibration", "test")
)


class Partition(str, Enum):
    """Corpus partitions. Fitting never peeks at test; T/τ fit on calibration only."""

    TRAIN = "train"
    DEV = "development"
    CALIBRATION = "calibration"
    TEST = "test"


class QuestionKind(str, Enum):
    """The three decision primitives; there is no fourth type."""

    NOUL = "noul"
    CHOICE = "choice"
    SCORE = "score"


StateInput = str | Mapping[str, Any] | Sequence[Any]
"""Encoded state: raw text, nested JSON-like mapping, or a list of strings."""

# Soft target π by question kind:
#   noul   -> float in [0, 1] = P(yes)
#   choice -> Mapping[option_name, float] simplex over options
#   score  -> Sequence[float] simplex over ordered levels, lowest first
SoftTarget = float | Mapping[str, float] | Sequence[float]


@dataclass(frozen=True, slots=True)
class Question:
    """One typed question carrying a soft target π for training."""

    type: QuestionKind
    target: SoftTarget
    #: Choice option names, of length k with 2 <= k <= 255.
    options: tuple[str, ...] | None = None
    #: Optional per-option descriptions; null is allowed.
    option_descriptions: Mapping[str, str | None] | None = None
    #: Score rubric levels, lowest first, of length L with 2 <= L <= 10.
    levels: tuple[str, ...] | None = None
    #: Free-form prompt or stem for the question, not an HTTP field.
    text: str | None = None

    def __post_init__(self) -> None:
        kind = (
            self.type
            if isinstance(self.type, QuestionKind)
            else QuestionKind(self.type)
        )
        if kind is not self.type:
            object.__setattr__(self, "type", kind)

        if kind is QuestionKind.NOUL:
            if not isinstance(self.target, (int, float)):
                raise TypeError("noul target must be a float in [0, 1]")
            if not 0.0 <= float(self.target) <= 1.0:
                raise ValueError("noul target must be in [0, 1]")
            if self.options is not None or self.levels is not None:
                raise ValueError("noul must not set options or levels")
        elif kind is QuestionKind.CHOICE:
            if self.options is None or len(self.options) < 2:
                raise ValueError("choice requires options with k >= 2")
            if len(self.options) > 255:
                raise ValueError("choice requires k <= 255")
            if len(set(self.options)) != len(self.options):
                raise ValueError("choice options must be unique")
            if not isinstance(self.target, Mapping):
                raise TypeError("choice target must be a mapping over option names")
            _validate_simplex_mapping(dict(self.target), set(self.options), kind="choice")
        elif kind is QuestionKind.SCORE:
            if self.levels is None or len(self.levels) < 2:
                raise ValueError("score requires levels with L >= 2")
            if len(self.levels) > 10:
                raise ValueError("score requires L <= 10")
            if not isinstance(self.target, Sequence) or isinstance(
                self.target, (str, bytes)
            ):
                raise TypeError("score target must be a sequence over levels")
            if len(self.target) != len(self.levels):
                raise ValueError("score target length must match levels")
            _validate_simplex_sequence(tuple(float(x) for x in self.target), kind="score")
        else:  # pragma: no cover - enum exhaustiveness
            raise ValueError(f"unknown question type: {kind!r}")


@dataclass(frozen=True, slots=True)
class TrainingExample:
    """One training or eval item: shared state plus typed questions with soft π."""

    state: StateInput
    questions: Mapping[str, Question]
    split: Partition
    corpus: str | None = None
    example_id: str | None = None
    images: tuple[bytes, ...] = field(default_factory=tuple)
    meta: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        partition_value = self.split if isinstance(self.split, Partition) else parse_partition(self.split)
        if partition_value is not self.split:
            object.__setattr__(self, "split", partition_value)
        if not self.questions:
            raise ValueError("example must contain at least one question")
        # Freeze mapping copies so callers cannot mutate them after construction.
        object.__setattr__(self, "questions", dict(self.questions))
        if self.meta and not isinstance(self.meta, dict):
            object.__setattr__(self, "meta", dict(self.meta))


def parse_partition(name: str | Partition) -> Partition:
    """Parse and validate a split name.

    Splits must be assigned before any checkpoint is selected. Calibration
    alone fits T(type, k) and τ(type, k); test is opened only once.
    """
    if isinstance(name, Partition):
        return name
    normalized = str(name).strip().lower()
    # Common HF aliases mapped to Kane split names.
    alias_map = {
        "train": Partition.TRAIN,
        "development": Partition.DEV,
        "dev": Partition.DEV,
        "validation": Partition.DEV,
        "val": Partition.DEV,
        "calibration": Partition.CALIBRATION,
        "calib": Partition.CALIBRATION,
        "test": Partition.TEST,
    }
    if normalized not in alias_map:
        raise ValueError(
            f"unknown split {name!r}; expected one of "
            f"{sorted(PARTITION_NAMES)} (aliases: dev/validation→development, "
            "calib→calibration)"
        )
    return alias_map[normalized]


def canonical_partition_name(name: str | Partition) -> PartitionName:
    """Return the canonical PartitionName string after validation."""
    return parse_partition(name).value  # type: ignore[return-value]


def _validate_simplex_mapping(
    target: Mapping[str, float],
    allowed_names: set[str],
    *,
    kind: str,
    tolerance: float = 1e-6,
) -> None:
    target_keys = set(target)
    if target_keys != allowed_names:
        raise ValueError(
            f"{kind} target keys {sorted(target_keys)} must equal options {sorted(allowed_names)}"
        )
    masses = [float(target[k]) for k in allowed_names]
    if any(mass < -tolerance for mass in masses):
        raise ValueError(f"{kind} target has negative mass")
    mass_total = sum(masses)
    if abs(mass_total - 1.0) > tolerance:
        raise ValueError(f"{kind} target must sum to 1 (got {mass_total})")


def _validate_simplex_sequence(
    masses: Sequence[float], *, kind: str, tolerance: float = 1e-6
) -> None:
    if any(mass < -tolerance for mass in masses):
        raise ValueError(f"{kind} target has negative mass")
    mass_total = sum(masses)
    if abs(mass_total - 1.0) > tolerance:
        raise ValueError(f"{kind} target must sum to 1 (got {mass_total})")
