"""Streaming text-mix loader with per-corpus caps, friendly to laptop smoke runs.

Full Civil Comments / MS MARCO / MNLI must not be downloaded onto a small
laptop for the smoke — streaming plus ``max_examples_per_corpus`` is the smoke.
If a corpus 404s, is gated, or fails TLS, log and continue; do not crash the
whole mix. Record which corpora actually yielded rows.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Mapping

from kane.data.mappers import DATASET_LOAD_ARGS, SPLIT_OVERRIDES, mapper_for
from kane.data.registry import CorpusUse, training_corpora, lookup_corpus
from kane.data.schema import TrainingExample, Partition
from kane.data.splits import PartitionBundle, carve_partitions

logger = logging.getLogger(__name__)


@dataclass
class LoadStats:
    """Which corpora yielded rows versus which were skipped, with the error."""

    yielded: dict[str, int] = field(default_factory=dict)
    skipped: dict[str, str] = field(default_factory=dict)

    def record_yield(self, corpus_id: str, count: int) -> None:
        self.yielded[corpus_id] = self.yielded.get(corpus_id, 0) + count

    def record_skip(self, corpus_id: str, error: str) -> None:
        self.skipped[corpus_id] = error


@dataclass
class CorpusMix:
    """Loaded (capped) examples together with yield/skip stats."""

    examples: list[TrainingExample]
    stats: LoadStats
    splits: PartitionBundle | None = None


def nested_get(settings: Mapping[str, Any], *keys: str, default: Any = None) -> Any:
    cur: Any = settings
    for key in keys:
        if not isinstance(cur, Mapping) or key not in cur:
            return default
        cur = cur[key]
    return cur


def build_corpus_mix(settings: Mapping[str, Any] | None = None) -> CorpusMix:
    """Stream up to ``max_examples_per_corpus`` rows from each mapped text corpus.

    Parameters (via config mapping, all optional)
    ----------
    data.corpora : list[str]
        Registry ids to include; default = all text corpora with role
        ``CorpusUse.TRAIN_POOL``.
    data.max_examples_per_corpus : int
        Per-corpus cap (smoke default 8–32).
    data.seed : int
        Used when carving development / calibration.
    data.development_fraction / data.calibration_fraction : float
        Held-out slices carved from the loaded pool, not the same full val split.
    """
    settings = dict(settings or {})
    raw_limit = nested_get(settings, "data", "max_examples_per_corpus", default=None)
    if raw_limit in (None, "", "null"):
        per_corpus_limit = None
    else:
        per_corpus_limit = int(raw_limit)
    seed = int(
        nested_get(settings, "data", "seed", default=None)
        or nested_get(settings, "seed", default=0)
        or 0
    )
    development_share = float(
        nested_get(settings, "data", "development_fraction", default=0.1) or 0.1
    )
    calibration_share = float(
        nested_get(settings, "data", "calibration_fraction", default=0.1) or 0.1
    )
    selected_corpora = nested_get(settings, "data", "corpora", default=None)
    if selected_corpora is None:
        selected_corpora = [
            s.id
            for s in training_corpora()
            if s.modality == "text" and s.role is CorpusUse.TRAIN_POOL
        ]

    # Import lazily so the kane.data core stays free of torch/datasets at import time.
    from kane.data.loaders import stream_corpus

    load_stats = LoadStats()
    collected: list[TrainingExample] = []

    for corpus_id in selected_corpora:
        try:
            entry = lookup_corpus(corpus_id)
        except KeyError as exc:
            load_stats.record_skip(str(corpus_id), f"unknown corpus: {exc}")
            logger.warning("skip corpus %s: unknown", corpus_id)
            continue
        if entry.role not in (CorpusUse.TRAIN_POOL, CorpusUse.VISION_POOL):
            load_stats.record_skip(entry.id, "not a train corpus")
            continue
        if entry.hf_id is None:
            load_stats.record_skip(entry.id, "no hf_id (probe)")
            continue

        try:
            converter = mapper_for(entry)
        except NotImplementedError as exc:
            load_stats.record_skip(entry.id, str(exc))
            logger.warning("skip corpus %s: %s", entry.id, exc)
            continue

        yielded = 0
        try:
            for training_example in stream_corpus(
                entry.id,
                Partition.TRAIN,
                stream=True,
                row_limit=per_corpus_limit,
                row_mapper=converter,
                download_requested=False,
                dataset_split=SPLIT_OVERRIDES.get(entry.id),
                dataset_kwargs=DATASET_LOAD_ARGS.get(entry.id),
            ):
                collected.append(training_example)
                yielded += 1
        except Exception as exc:  # noqa: BLE001 — smoke must continue on 404/gated/TLS
            load_stats.record_skip(entry.id, f"{type(exc).__name__}: {exc}")
            logger.warning("skip corpus %s: %s", entry.id, exc)
            continue

        if yielded == 0:
            load_stats.record_skip(entry.id, "mapped 0 rows")
            logger.warning("corpus %s yielded 0 rows", entry.id)
        else:
            load_stats.record_yield(entry.id, yielded)
            logger.info("corpus %s yielded %d rows", entry.id, yielded)

    partitions = None
    if collected:
        # Carve before any checkpoint is chosen. Never alias development and
        # calibration to the same full validation split.
        partitions = carve_partitions(
            collected,
            seed=seed,
            development_share=development_share,
            calibration_share=calibration_share,
        )
        # The training pool is the carved train split only. Two-pole pairs are
        # added afterwards, so calibration keeps unimodal human labels.
        collected = list(partitions.train)

    blend_count = int(nested_get(settings, "data", "two_pole_pairs", default=0) or 0)
    if blend_count and partitions is not None and partitions.train:
        blended = blend_opposite_poles(list(partitions.train), blend_count, seed)
        collected.extend(blended)
        if blended:
            load_stats.record_yield("two-pole", len(blended))

    return CorpusMix(examples=collected, stats=load_stats, splits=partitions)


def blend_opposite_poles(example_rows: list[TrainingExample], pair_count: int, seed: int) -> list[TrainingExample]:
    """Pair a low score with a high score. Both labels are human. The state is both texts.

    The target is an equal mixture, so the second CORN pole has something to
    fit. Levels must match. Pairs that share an argmax are skipped.
    """
    import random

    from kane.data.schema import Question, QuestionKind

    candidate_rows: list[tuple[TrainingExample, Any]] = []
    for training_example in example_rows:
        for question in training_example.questions.values():
            if question.type is not QuestionKind.SCORE or not isinstance(question.target, tuple):
                continue
            if len(question.target) < 2:
                continue
            candidate_rows.append((training_example, question))
    if len(candidate_rows) < 2:
        return []

    def dominant_level(question: Any) -> int:
        target = question.target
        return max(range(len(target)), key=lambda i: target[i])

    random_source = random.Random(seed)
    out: list[TrainingExample] = []
    for _ in range(pair_count):
        left_example, left_question = candidate_rows[random_source.randrange(len(candidate_rows))]
        right_example, right_question = candidate_rows[random_source.randrange(len(candidate_rows))]
        if len(left_question.target) != len(right_question.target):
            continue
        if dominant_level(left_question) == dominant_level(right_question):
            continue
        blended_target = tuple(
            0.5 * a + 0.5 * b for a, b in zip(left_question.target, right_question.target, strict=True)
        )
        target_total = sum(blended_target) or 1.0
        blended_target = tuple(x / target_total for x in blended_target)
        combined_state = f"{left_example.state}\n{right_example.state}"
        out.append(
            TrainingExample(
                state=combined_state,
                questions={
                    "two_pole": Question(
                        type=QuestionKind.SCORE,
                        target=blended_target,
                        levels=left_question.levels,
                        text=left_question.text,
                    )
                },
                split=Partition.TRAIN,
                corpus="two-pole",
            )
        )
    return out


def stream_training_examples(settings: Mapping[str, Any] | None = None):
    """Stream training rows; ``max_examples_per_corpus: null`` means the whole split."""
    settings = dict(settings or {})
    raw_limit = nested_get(settings, "data", "max_examples_per_corpus", default=None)
    per_corpus_limit = None if raw_limit in (None, "", "null") else int(raw_limit)
    selected_corpora = nested_get(settings, "data", "corpora", default=None)
    if selected_corpora is None:
        selected_corpora = [
            s.id
            for s in training_corpora()
            if s.modality == "text" and s.role is CorpusUse.TRAIN_POOL
        ]
    from kane.data.loaders import stream_corpus

    for corpus_id in selected_corpora:
        try:
            entry = lookup_corpus(corpus_id)
        except KeyError:
            continue
        if entry.role not in (CorpusUse.TRAIN_POOL, CorpusUse.VISION_POOL):
            continue
        if entry.hf_id is None:
            continue
        try:
            converter = mapper_for(entry)
        except NotImplementedError:
            continue
        try:
            yield from stream_corpus(
                entry.id,
                Partition.TRAIN,
                stream=True,
                row_limit=per_corpus_limit,
                row_mapper=converter,
                download_requested=False,
                dataset_split=SPLIT_OVERRIDES.get(entry.id),
                dataset_kwargs=DATASET_LOAD_ARGS.get(entry.id),
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("skip corpus %s: %s", entry.id, exc)


def build_corpus_mix_from_yaml(config_path: str) -> CorpusMix:
    """Load a YAML config, then call :func:`build_corpus_mix`."""
    try:
        import yaml as yaml_module
    except ImportError as exc:
        raise ImportError(
            "PyYAML is required to load training configs. "
            "pip install pyyaml  (or pip install kane[train])"
        ) from exc
    with open(config_path, encoding="utf-8") as handle:
        settings = yaml_module.safe_load(handle) or {}
    # Resolve extends: a system_one base versus a run yaml.
    if isinstance(settings, dict) and "extends" in settings:
        from pathlib import Path

        parent_name = settings["extends"]
        parent_path = Path(config_path).parent / (
            parent_name if str(parent_name).endswith((".yaml", ".yml")) else f"{parent_name}.yaml"
        )
        with open(parent_path, encoding="utf-8") as base_handle:
            parent_settings = yaml_module.safe_load(base_handle) or {}
        settings = merge_config_dicts(parent_settings, settings)
    return build_corpus_mix(settings)


def merge_config_dicts(parent_settings: dict, override: dict) -> dict:
    out = dict(parent_settings)
    for key, value in override.items():
        if key == "extends":
            continue
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = merge_config_dicts(out[key], value)
        else:
            out[key] = value
    return out
