"""Collate TrainingExample rows into tensors for DecisionModel / run_train_step.

Tokenizer for the text smoke
----------------------------
No 1B tokenizer is downloaded. This module uses a **whitespace + hash**
tokenizer: split on whitespace, then map each token to
``sha256(token) % vocab_size``. It is documented here so smoke runs stay
hermetic. Padding happens within the batch. Choice temperature and C(q) must use
the TRUE option count ``k`` (via ``choice_mask``), never the padded width. Score
uses the true ``L`` (``score_n_levels``), not phantom padded levels.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any, Mapping

import torch
from torch import Tensor

from kane.data.schema import TrainingExample, QuestionKind, StateInput


def flatten_state(state: StateInput) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        return json.dumps(dict(state), ensure_ascii=False, sort_keys=True, default=str)
    if isinstance(state, (list, tuple)):
        return "\n".join(str(x) for x in state)
    return str(state)


def hashed_token_ids(
    text: str,
    *,
    vocab_entries: int,
    max_tokens: int = 128,
) -> list[int]:
    """Whitespace + hash tokenizer for smoke runs; no 1B tokenizer download."""
    pieces = text.split() or [text[:64] or " "]
    hashed_ids: list[int] = []
    for piece in pieces[:max_tokens]:
        digest = hashlib.sha256(piece.encode("utf-8")).digest()
        hashed_ids.append(int.from_bytes(digest[:4], "big") % vocab_entries)
    if not hashed_ids:
        hashed_ids = [0]
    return hashed_ids


def hashed_option_vector(option_name: str, width: int) -> Tensor:
    digest = hashlib.sha256(option_name.encode("utf-8")).digest()
    values = [((digest[row_index % len(digest)] / 255.0) * 2.0 - 1.0) * 0.1 for row_index in range(width)]
    return torch.tensor(values, dtype=torch.float32)


def build_batch(
    examples: Sequence[TrainingExample],
    *,
    width: int,
    vocab_entries: int,
    max_tokens: int = 128,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Pad a sequence of TrainingExample rows into a training batch dict.

    The true ``k`` / ``L`` are preserved through ``choice_mask`` and
    ``score_n_levels``.
    """
    if not examples:
        raise ValueError("build_batch requires at least one example")

    encoded_rows = [
        hashed_token_ids(flatten_state(ex.state), vocab_entries=vocab_entries, max_tokens=max_tokens)
        for ex in examples
    ]
    max_length_in_batch = max(len(r) for r in encoded_rows)
    batch_size = len(examples)
    token_ids = torch.full((batch_size, max_length_in_batch), pad_token_id, dtype=torch.long)
    token_mask = torch.zeros(batch_size, max_length_in_batch, dtype=torch.bool)
    for row_index, token_row in enumerate(encoded_rows):
        row_length = len(token_row)
        token_ids[row_index, :row_length] = torch.tensor(token_row, dtype=torch.long)
        token_mask[row_index, :row_length] = True

    batch: dict[str, Any] = {
        "input_ids": token_ids,
        "attention_mask": token_mask,
        "corpora": [ex.corpus for ex in examples],
    }

    # Noul targets
    binary_targets: list[list[float]] = []
    for ex in examples:
        values = [
            float(q.target)
            for q in ex.questions.values()
            if q.type is QuestionKind.NOUL and isinstance(q.target, (int, float))
        ]
        binary_targets.append(values)
    max_binary_questions = max((len(target_value) for target_value in binary_targets), default=0)
    if max_binary_questions > 0:
        binary_tensor = torch.zeros(batch_size, max_binary_questions, dtype=torch.float32)
        for row_index, values in enumerate(binary_targets):
            for question_index, target_value in enumerate(values):
                binary_tensor[row_index, question_index] = target_value
        batch["noul_count"] = max_binary_questions
        batch["noul_target"] = binary_tensor

    # Choice targets
    option_lists: list[list[tuple[str, ...]]] = []
    option_targets: list[list[dict[str, float]]] = []
    for ex in examples:
        per_example_options: list[tuple[str, ...]] = []
        per_example_targets: list[dict[str, float]] = []
        for q in ex.questions.values():
            if q.type is QuestionKind.CHOICE and q.options is not None:
                per_example_options.append(q.options)
                assert isinstance(q.target, Mapping)
                per_example_targets.append(dict(q.target))
        option_lists.append(per_example_options)
        option_targets.append(per_example_targets)
    max_choice_questions = max((len(target_value) for target_value in option_lists), default=0)
    max_option_count = 0
    for per_example_options in option_lists:
        for option_names in per_example_options:
            max_option_count = max(max_option_count, len(option_names))
    if max_choice_questions > 0 and max_option_count >= 2:
        option_tensor = torch.zeros(batch_size, max_choice_questions, max_option_count, width)
        option_mask_tensor = torch.zeros(batch_size, max_choice_questions, max_option_count, dtype=torch.bool)
        target_tensor = torch.zeros(batch_size, max_choice_questions, max_option_count)
        true_count_tensor = torch.zeros(batch_size, max_choice_questions, dtype=torch.long)
        for row_index, (per_example_options, per_example_targets) in enumerate(zip(option_lists, option_targets)):
            for question_index, (option_names, target_map) in enumerate(zip(per_example_options, per_example_targets)):
                option_count = len(option_names)
                true_count_tensor[row_index, question_index] = option_count
                for option_index, option_name in enumerate(option_names):
                    option_tensor[row_index, question_index, option_index] = hashed_option_vector(option_name, width)
                    option_mask_tensor[row_index, question_index, option_index] = True
                    target_tensor[row_index, question_index, option_index] = float(target_map.get(option_name, 0.0))
        batch["choice_options"] = option_tensor
        batch["choice_mask"] = option_mask_tensor
        batch["choice_target"] = target_tensor
        batch["choice_true_k"] = true_count_tensor

    # Score targets
    level_lists: list[list[tuple[str, ...]]] = []
    level_targets: list[list[tuple[float, ...]]] = []
    for ex in examples:
        per_example_levels: list[tuple[str, ...]] = []
        per_example_level_targets: list[tuple[float, ...]] = []
        for q in ex.questions.values():
            if q.type is QuestionKind.SCORE and q.levels is not None:
                per_example_levels.append(q.levels)
                assert isinstance(q.target, Sequence)
                per_example_level_targets.append(tuple(float(x) for x in q.target))
        level_lists.append(per_example_levels)
        level_targets.append(per_example_level_targets)
    max_score_questions = max((len(target_value) for target_value in level_lists), default=0)
    max_level_count = 0
    for per_example_levels in level_lists:
        for levels in per_example_levels:
            max_level_count = max(max_level_count, len(levels))
    if max_score_questions > 0 and max_level_count >= 2:
        # Use one L for the batch tensor: the largest true L, never a phantom
        # width beyond any example's levels. Temperature / C(q) use this true
        # max when all rows share L; the per-row true L lives in score_true_l.
        target_tensor = torch.zeros(batch_size, max_score_questions, max_level_count)
        level_true_tensor = torch.zeros(batch_size, max_score_questions, dtype=torch.long)
        for row_index, (per_example_levels, per_example_level_targets) in enumerate(zip(level_lists, level_targets)):
            for question_index, (levels, level_target) in enumerate(zip(per_example_levels, per_example_level_targets)):
                level_count = len(levels)
                level_true_tensor[row_index, question_index] = level_count
                for option_index in range(level_count):
                    target_tensor[row_index, question_index, option_index] = level_target[option_index]
        batch["score_count"] = max_score_questions
        batch["score_n_levels"] = max_level_count  # largest true L in the batch, no padded phantom
        batch["score_target"] = target_tensor
        batch["score_true_l"] = level_true_tensor

    return batch
