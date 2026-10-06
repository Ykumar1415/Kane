"""Allowed transforms for a human item; no new target for the original questions."""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, replace
from typing import Any, Mapping

from kane.data.schema import TrainingExample, Question, QuestionKind, StateInput


@dataclass(frozen=True, slots=True)
class AugmentOptions:
    """Which allowed transforms to apply; each is a no-op when False."""

    paraphrase: bool = False
    shuffle_options: bool = False
    flip_state: bool = False
    inject_distractor: bool = False
    seed: int | None = None


def apply_augmentations(
    example: TrainingExample,
    settings: AugmentOptions | None = None,
    *,
    paraphrase: bool = False,
    shuffle_options: bool = False,
    flip_state: bool = False,
    inject_distractor: bool = False,
    seed: int | None = None,
    random_source: random.Random | None = None,
) -> TrainingExample:
    """Apply allowed human-item transforms while preserving original question targets.

    Allowed (docs/data.md):
      - paraphrase (stub: whitespace normalize / identity)
      - shuffle option order (choice/score support order; π follows)
      - flip the state between raw text and nested JSON
      - inject a random distractor question with a construction-certain target

    No model-written labels. Transforms never invent a new π for existing questions.
    """
    if settings is not None:
        paraphrase = settings.paraphrase
        shuffle_options = settings.shuffle_options
        flip_state = settings.flip_state
        inject_distractor = settings.inject_distractor
        if seed is None:
            seed = settings.seed

    random_source = random_source or random.Random(seed)

    current_state = normalize_state_text(example.state) if paraphrase else example.state
    if flip_state:
        current_state = swap_state_form(current_state)

    question_map: dict[str, Question] = dict(example.questions)
    if shuffle_options:
        question_map = {
            question_id: permute_question_options(question, random_source) for question_id, question in question_map.items()
        }

    if inject_distractor:
        question_map = add_distractor_question(question_map, random_source)

    return replace(example, state=current_state, questions=question_map)


def normalize_state_text(current_state: StateInput) -> StateInput:
    """Paraphrase stub: normalize text whitespace, identity for structured state."""
    if isinstance(current_state, str):
        return " ".join(current_state.split())
    if isinstance(current_state, Mapping):
        return {option_name: normalize_state_text(value) if isinstance(value, (str, Mapping, list)) else value
                for option_name, value in current_state.items()}  # type: ignore[misc]
    if isinstance(current_state, list):
        return [normalize_state_text(left) if isinstance(left, (str, Mapping, list)) else left
                for left in current_state]
    return current_state


def swap_state_form(current_state: StateInput) -> StateInput:
    """Flip the state between raw text and nested JSON (dict).

    - JSON object string → parsed dict
    - dict → compact JSON string
    - list[str] → JSON string; JSON array string → list
    All other values are returned unchanged.
    """
    if isinstance(current_state, str):
        stripped = current_state.strip()
        if not stripped:
            return current_state
        try:
            decoded = json.loads(stripped)
        except json.JSONDecodeError:
            # Wrap plain text in a single-field JSON object.
            return {"text": current_state}
        if isinstance(decoded, dict):
            return decoded
        if isinstance(decoded, list):
            return decoded
        return {"value": decoded}

    if isinstance(current_state, Mapping):
        return json.dumps(dict(current_state), ensure_ascii=False, separators=(",", ":"))

    if isinstance(current_state, list):
        return json.dumps(list(current_state), ensure_ascii=False, separators=(",", ":"))

    return current_state


def permute_question_options(
    question: Question, random_source: random.Random
) -> Question:
    """Permute the choice option order (or score level order). The target π follows.

    Noul is unchanged. Descriptions move along with option names.
    """
    if question.type is QuestionKind.NOUL:
        return question

    if question.type is QuestionKind.CHOICE:
        assert question.options is not None
        assert isinstance(question.target, Mapping)
        shuffled = list(question.options)
        random_source.shuffle(shuffled)
        reordered_target = {name: float(question.target[name]) for name in shuffled}
        reordered_descriptions = None
        if question.option_descriptions is not None:
            reordered_descriptions = {
                name: question.option_descriptions.get(name) for name in shuffled
            }
        return replace(
            question,
            options=tuple(shuffled),
            target=reordered_target,
            option_descriptions=reordered_descriptions,
        )

    if question.type is QuestionKind.SCORE:
        assert question.levels is not None
        assert isinstance(question.target, (list, tuple))
        # Score levels are ordinal, so shuffling would break their order;
        # shuffling only a *display* copy for choice-like menus is wrong.
        # The allowed "shuffle option order" transform applies to choice options.
        # For score, keep the level order and target as an identity.
        return question

    return question


def add_distractor_question(
    question_map: Mapping[str, Question],
    random_source: random.Random,
) -> dict[str, Question]:
    """Inject a construction-certain distractor noul; existing targets stay untouched.

    The distractor asks whether a nonce token appears in the question map key;
    by construction the answer is yes (π=1). This adds no model-written label
    and leaves the original targets unchanged.
    """
    result = dict(question_map)
    nonce_token = f"distractor_{random_source.randrange(1_000_000_000)}"
    # Ensure the key is unique.
    distractor_id = nonce_token
    while distractor_id in result:
        distractor_id = f"distractor_{random_source.randrange(1_000_000_000)}"
    result[distractor_id] = Question(
        type=QuestionKind.NOUL,
        target=1.0,
        text=f"Is question id {distractor_id} present in this request?",
    )
    return result


def same_targets(
    left_item: Mapping[str, Question],
    right_item: Mapping[str, Question],
    *,
    ignore_keys: set[str] | None = None,
) -> bool:
    """Compare soft targets for shared question ids, ignoring distractors."""
    ignored = ignore_keys or set()
    shared_ids = (set(left_item) & set(right_item)) - ignored
    for question_id in shared_ids:
        if not targets_close(left_item[question_id].target, right_item[question_id].target):
            return False
    return True


def targets_close(left: Any, right: Any, tol: float = 1e-9) -> bool:
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return abs(float(left) - float(right)) <= tol
    if isinstance(left, Mapping) and isinstance(right, Mapping):
        if set(left) != set(right):
            return False
        return all(abs(float(left[option_name]) - float(right[option_name])) <= tol for option_name in left)
    if isinstance(left, (list, tuple)) and isinstance(right, (list, tuple)):
        if len(left) != len(right):
            return False
        return all(abs(float(left_item) - float(right_item)) <= tol for left_item, right_item in zip(left, right))
    return left == right
