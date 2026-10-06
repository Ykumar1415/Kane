"""Training-data package for Kane: schema, corpus registry, soft labels, transforms, loaders.

The core modules (schema / registry / labels / transforms / splits) import
neither torch nor Hugging Face ``datasets``. Streaming loaders need the
``pip install kane[data]`` extra. Collate and the text mix import torch and
datasets lazily.

Train / development / calibration / test splits are fixed **before** any
checkpoint is selected. Soft targets π are annotator vote shares.
"""

from __future__ import annotations

from kane.data.labels import vote_distribution, binary_vote_share
from kane.data.loaders import (
    example_from_mapping,
    records_to_examples,
    stream_corpus,
    import_datasets,
)
from kane.data.registry import (
    CORPUS_CATALOG,
    CorpusUse,
    CorpusEntry,
    allows_training_split,
    training_corpora,
    lookup_corpus,
    is_holdout,
    usable_for_selection,
)
from kane.data.schema import (
    PARTITION_NAMES,
    TrainingExample,
    Question,
    QuestionKind,
    Partition,
    PartitionName,
    SoftTarget,
    parse_partition,
    canonical_partition_name,
)
from kane.data.splits import PartitionBundle, carve_banking77_partitions, carve_partitions
from kane.data.transforms import (
    AugmentOptions,
    apply_augmentations,
    swap_state_form,
    normalize_state_text,
    same_targets,
)


def __getattr__(name: str):
    if name == "build_corpus_mix":
        from kane.data.mix import build_corpus_mix

        return build_corpus_mix
    if name == "CorpusMix":
        from kane.data.mix import CorpusMix

        return CorpusMix
    if name == "LoadStats":
        from kane.data.mix import LoadStats

        return LoadStats
    if name == "build_batch":
        from kane.data.collate import build_batch

        return build_batch
    if name == "BANKING77_INTENTS":
        from kane.data.banking77_intents import BANKING77_INTENTS

        return BANKING77_INTENTS
    if name == "banking77_row":
        from kane.data.mappers import banking77_row

        return banking77_row
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    # Schema types
    "Partition",
    "PartitionName",
    "PARTITION_NAMES",
    "QuestionKind",
    "Question",
    "TrainingExample",
    "SoftTarget",
    "parse_partition",
    "canonical_partition_name",
    # Corpus registry
    "CORPUS_CATALOG",
    "CorpusEntry",
    "CorpusUse",
    "lookup_corpus",
    "training_corpora",
    "is_holdout",
    "allows_training_split",
    "usable_for_selection",
    # Soft labels
    "vote_distribution",
    "binary_vote_share",
    # Augmentation transforms
    "AugmentOptions",
    "apply_augmentations",
    "normalize_state_text",
    "swap_state_form",
    "same_targets",
    # Split carving
    "PartitionBundle",
    "carve_partitions",
    "carve_banking77_partitions",
    # Loader helpers (datasets optional)
    "import_datasets",
    "stream_corpus",
    "records_to_examples",
    "example_from_mapping",
    # Lazily imported: mix / collate / banking77
    "build_corpus_mix",
    "CorpusMix",
    "LoadStats",
    "build_batch",
    "BANKING77_INTENTS",
    "banking77_row",
]
