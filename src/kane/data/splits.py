"""Split carving: development and calibration must not alias the same full val set.

Calibration is a held-out slice of train, or of validation when that is all
that exists, carved with a fixed seed **before** any checkpoint is chosen.
BANKING77 has no validation split: carve dev/calibration from train and never
touch the official test for selection.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, replace
from typing import Sequence

from kane.data.schema import TrainingExample, Partition


@dataclass(frozen=True, slots=True)
class PartitionBundle:
    """Train, development, and calibration partitions; test stays untouched."""

    train: list[TrainingExample]
    development: list[TrainingExample]
    calibration: list[TrainingExample]


def carve_partitions(
    example_rows: Sequence[TrainingExample],
    *,
    seed: int = 0,
    development_share: float = 0.1,
    calibration_share: float = 0.1,
    source_partition: Partition = Partition.TRAIN,
) -> PartitionBundle:
    """Carve development and calibration from ``examples`` using a fixed seed.

    This does **not** alias development and calibration to the same full
    validation split. Fractions are taken sequentially from a shuffled copy;
    the remaining rows stay in train. Rows originally marked test are refused.
    """
    if development_share < 0 or calibration_share < 0:
        raise ValueError("fractions must be non-negative")
    if development_share + calibration_share >= 1.0:
        raise ValueError("development_fraction + calibration_fraction must be < 1")

    shuffled_rows = list(example_rows)
    for row in shuffled_rows:
        if row.split is Partition.TEST:
            raise ValueError(
                "carve_partitions refuses test-split examples; never use official "
                "test for selection or calibration carving"
            )

    random_source = random.Random(seed)
    random_source.shuffle(shuffled_rows)
    row_count = len(shuffled_rows)
    calibration_count = int(row_count * calibration_share)
    development_count = int(row_count * development_share)
    # When possible, keep at least one row in each non-empty requested slice.
    if calibration_share > 0 and row_count >= 3 and calibration_count == 0:
        calibration_count = 1
    if development_share > 0 and row_count >= 3 and development_count == 0:
        development_count = 1
    if calibration_count + development_count >= row_count and row_count >= 3:
        calibration_count = max(1, min(calibration_count, row_count // 3))
        development_count = max(1, min(development_count, (row_count - calibration_count) // 2))

    calibration_rows = shuffled_rows[:calibration_count]
    development_rows = shuffled_rows[calibration_count : calibration_count + development_count]
    training_rows = shuffled_rows[calibration_count + development_count :]

    def retag_rows(rows: list[TrainingExample], partition: Partition) -> list[TrainingExample]:
        return [replace(row, split=partition) for row in rows]

    return PartitionBundle(
        train=retag_rows(training_rows, Partition.TRAIN),
        development=retag_rows(development_rows, Partition.DEV),
        calibration=retag_rows(calibration_rows, Partition.CALIBRATION),
    )


def carve_banking77_partitions(
    train_examples: Sequence[TrainingExample],
    *,
    seed: int = 0,
    development_share: float = 0.1,
    calibration_share: float = 0.1,
) -> PartitionBundle:
    """BANKING77 has no validation split, so carve from train only.

    The official test split must never enter this function.
    """
    return carve_partitions(
        train_examples,
        seed=seed,
        development_share=development_share,
        calibration_share=calibration_share,
        source_partition=Partition.TRAIN,
    )
