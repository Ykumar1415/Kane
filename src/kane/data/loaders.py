"""Streaming loaders for public HF datasets (optional ``kane[data]`` extra).

This module never downloads corpora at import time. Callers that invoke
``stream_corpus`` must have ``datasets`` installed; tests must rely on
in-memory fixtures only and must not hit the network.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping
from typing import Any

from kane.data.registry import CORPUS_CATALOG, CorpusEntry, lookup_corpus
from kane.data.schema import (
    TrainingExample,
    Question,
    QuestionKind,
    Partition,
    parse_partition,
)

RowConverter = Callable[[dict[str, Any], Partition, CorpusEntry], TrainingExample | None]


def import_datasets() -> Any:
    """Import Hugging Face ``datasets``, or raise a clear ImportError."""
    try:
        import datasets as datasets_module  # type: ignore[import-untyped]
    except ImportError as exc:
        raise ImportError(
            "Hugging Face datasets is required for corpus streaming. "
            "Install the optional extra: pip install kane[data]"
        ) from exc
    return datasets_module


def stream_corpus(
    corpus_name: str,
    partition: Partition | str,
    *,
    stream: bool = True,
    row_limit: int | None = None,
    dataset_split: str | None = None,
    row_mapper: RowConverter | None = None,
    download_requested: bool = False,
    dataset_kwargs: Mapping[str, Any] | None = None,
) -> Iterator[TrainingExample]:
    """Stream examples from a registered public HF corpus.

    **Streaming-only public API.** This package never materializes full
    training corpora. Keep ``download=False`` and ``streaming=True``.

    Parameters
    ----------
    corpus_name:
        Registry id or alias (e.g. ``\"BANKING77\"``, ``\"google/boolq\"``).
    partition:
        Kane split name (train / development / calibration / test).
        Development and calibration are **not** silently aliased to the same
        full HF validation split by callers that carve locally — prefer
        :func:`kane.data.splits.carve_partitions` after streaming train.
    stream:
        Prefer HF streaming mode (no full local materialization).
    row_limit:
        Optional cap on yielded examples (useful for dry runs / smoke).
    dataset_split:
        Override the HF split string; by default it is mapped from the Kane split.
    row_mapper:
        Optional row→TrainingExample converter. If omitted, a built-in mapper is used.
    download_requested:
        Must stay False. Setting True raises ``ValueError``.
    dataset_kwargs:
        Extra kwargs for ``datasets.load_dataset`` (e.g. ``name=`` config).
    """
    if download_requested:
        raise ValueError(
            "stream_corpus is streaming-only: download_requested=True is refused. "
            "Keep download_requested=False and stream=True (pip install kane[data]). "
            "Full corpus downloads are out of scope for this package API."
        )

    datasets_module = import_datasets()
    entry = lookup_corpus(corpus_name)
    partition = parse_partition(partition)

    if entry.entirely_held_out and partition is Partition.TRAIN:
        raise ValueError(
            f"corpus {entry.id!r} is entirely held out and must not enter "
            "the training mix"
        )

    if entry.hf_id is None:
        raise ValueError(
            f"corpus {entry.id!r} has no hf_id (compiled/local probe); "
            "build examples in-memory instead of streaming"
        )

    dataset_split_name = dataset_split or default_dataset_split(entry, partition)
    converter = row_mapper or builtin_converter(entry)
    dataset_load_args: dict[str, Any] = dict(dataset_kwargs or {})

    # Avoid a silent full download on a cold cache by streaming.
    dataset_stream = datasets_module.load_dataset(
        entry.hf_id,
        split=dataset_split_name,
        streaming=stream,
        **dataset_load_args,
    )

    yielded = 0
    for record in dataset_stream:
        if not isinstance(record, Mapping):
            record = dict(record)
        training_example = converter(dict(record), partition, entry)
        if training_example is None:
            continue
        yield training_example
        yielded += 1
        if row_limit is not None and yielded >= row_limit:
            return


def records_to_examples(
    records: list[TrainingExample] | list[dict[str, Any]],
) -> list[TrainingExample]:
    """In-memory fixture helper: pass through TrainingExample rows or build them from dicts."""
    out: list[TrainingExample] = []
    for record in records:
        if isinstance(record, TrainingExample):
            out.append(record)
        else:
            out.append(example_from_mapping(record))
    return out


def example_from_mapping(record: Mapping[str, Any]) -> TrainingExample:
    """Build a ``TrainingExample`` from a plain dict (tests / fixtures)."""
    questions: dict[str, Question] = {}
    raw_questions = record["questions"]
    for question_id, question_payload in raw_questions.items():
        question_kind = question_payload["type"] if isinstance(question_payload["type"], QuestionKind) else QuestionKind(question_payload["type"])
        option_names = question_payload.get("options")
        level_names = question_payload.get("levels")
        questions[question_id] = Question(
            type=question_kind,
            target=question_payload["target"],
            options=tuple(option_names) if option_names is not None else None,
            option_descriptions=question_payload.get("option_descriptions"),
            levels=tuple(level_names) if level_names is not None else None,
            text=question_payload.get("text"),
        )
    image_blobs = record.get("images") or ()
    return TrainingExample(
        state=record["state"],
        questions=questions,
        split=parse_partition(record["split"]),
        corpus=record.get("corpus"),
        example_id=record.get("example_id"),
        images=tuple(image_blobs),
        meta=dict(record.get("meta") or {}),
    )


def default_dataset_split(entry: CorpusEntry, partition: Partition) -> str:
    """Map a Kane partition → a conventional HF split string.

    Calibration / development are expected to be **carved** from train (or
    from a single validation pool) by :mod:`kane.data.splits` — this helper
    only picks an HF split string when someone streams those names directly.
    It does **not** mean development and calibration are the same carved set.
    """
    if partition is Partition.TRAIN:
        if "train" in entry.train_mix_hf_splits:
            return "train"
        if entry.train_mix_hf_splits:
            return sorted(entry.train_mix_hf_splits)[0]
        return "train"
    if partition is Partition.DEV:
        return "validation"
    if partition is Partition.CALIBRATION:
        # Prefer an explicit calibration HF split if one ever exists; otherwise
        # callers should carve from train rather than aliasing full validation.
        return "validation"
    return "test"


def builtin_converter(entry: CorpusEntry) -> RowConverter:
    """Dispatch to :mod:`kane.data.mappers` for each text train-mix corpus."""
    try:
        from kane.data.mappers import mapper_for

        return mapper_for(entry)
    except NotImplementedError:

        def _missing_mapper(
            record: dict[str, Any], partition: Partition, entry: CorpusEntry
        ) -> TrainingExample | None:
            raise NotImplementedError(
                f"no built-in row mapper for {entry.id!r}; pass row_mapper= to "
                "stream_corpus, or use records_to_examples for fixtures"
            )

        return _missing_mapper


# Re-export the registry for callers that import this module only.
__all__ = [
    "import_datasets",
    "stream_corpus",
    "records_to_examples",
    "example_from_mapping",
    "CORPUS_CATALOG",
]
