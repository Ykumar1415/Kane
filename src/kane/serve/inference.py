"""Answer generation: prefer the tiny untrained network smoke path; always have a stub."""

from __future__ import annotations

import hashlib
import math
from typing import Any, Mapping, Sequence

from kane.serve.confidence import certainty

# Temperature for the deterministic stub softmax, keeping mass away from 0 and 1.
STUB_TEMPERATURE = 1.0


def normalized_exp(logit_values: Sequence[float], temp_scale: float = STUB_TEMPERATURE) -> list[float]:
    temperature_value = max(float(temp_scale), 1e-8)
    scaled_logits = [float(x) / temperature_value for x in logit_values]
    max_logit = max(scaled_logits)
    exponentials = [math.exp(x - max_logit) for x in scaled_logits]
    normalizer = sum(exponentials) or 1.0
    return [e / normalizer for e in exponentials]


def hashed_logits(seed_text: str, count: int) -> list[float]:
    """Build deterministic pseudo-logits from a seed string (no RNG or torch)."""
    logits: list[float] = []
    for index in range(count):
        hash_bytes = hashlib.sha256(f"{seed_text}:{index}".encode("utf-8")).digest()
        # Turn 8 bytes into a roughly standard-normal float
        uniform = int.from_bytes(hash_bytes[:8], "big") / float(2**64 - 1)
        logits.append((uniform - 0.5) * 4.0)
    return logits


def noul_payload(seed_text: str) -> dict[str, Any]:
    logit_value = hashed_logits(seed_text, 1)[0]
    yes_probability = 1.0 / (1.0 + math.exp(-logit_value))
    return {"type": "noul", "noul": float(yes_probability)}


def choice_payload(seed_text: str, option_map: Mapping[str, Any]) -> dict[str, Any]:
    option_names = list(option_map.keys())
    option_count = len(option_names)
    simplex = normalized_exp(hashed_logits(seed_text, option_count))
    probability_map = {
        name: float(prob)
        for name, prob in zip(option_names, simplex, strict=True)
    }
    top_option = max(probability_map, key=probability_map.get)  # type: ignore[arg-type]
    return {
        "type": "choice",
        "choice": top_option,
        "probabilities": probability_map,
        "confidence": float(certainty(list(probability_map.values()))),
    }


def score_payload(seed_text: str, option_map: Sequence[Any]) -> dict[str, Any]:
    rubric = list(option_map)
    level_count = len(rubric)
    simplex = normalized_exp(hashed_logits(seed_text, level_count))
    # Per architecture.md, legend is an ordered array (lowest first), not a map.
    legend = [rubric[index] for index in range(level_count)]
    probability_map = {
        str(index): float(simplex[index]) for index in range(level_count)
    }
    expected_level = sum(index * simplex[index] for index in range(level_count))
    return {
        "type": "score",
        "score": float(expected_level),
        "legend": legend,
        "probabilities": probability_map,
        "confidence": float(certainty(simplex)),
    }


def state_fingerprint(request_state: Any) -> str:
    """Hash the full state so opposite meanings never share a noul seed.

    Uses the whole ``repr(request_state)`` rather than a truncated prefix or
    yes/no keywords alone, so affirmative and negative payloads diverge.
    """
    hash_bytes = hashlib.sha256(
        repr(request_state).encode("utf-8", errors="surrogateescape")
    ).hexdigest()
    return hash_bytes


def fallback_answers(request_state: Any, question_map: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """Deterministic, schema-valid answers with neither torch nor weights.

    This is the documented behaviour when no checkpoint is loaded: still
    returning noul / choice / score shapes with ``C(q)`` on choice and score.
    Noul depends on full state content via :func:`state_fingerprint`.
    """
    state_hash = state_fingerprint(request_state)
    answer_map: dict[str, Any] = {}
    for question_id, question_payload in question_map.items():
        seed_text = f"{state_hash}|{question_id}|{question_payload.get('type')}"
        question_kind = question_payload["type"]
        if question_kind == "noul":
            answer_map[question_id] = noul_payload(seed_text)
        elif question_kind == "choice":
            answer_map[question_id] = choice_payload(seed_text, question_payload["criteria"])
        elif question_kind == "score":
            answer_map[question_id] = score_payload(seed_text, question_payload["criteria"])
        else:
            raise ValueError(f"unknown question type {question_kind!r}")
    return answer_map


def try_network_answers(
    request_state: Any,
    question_map: Mapping[str, Mapping[str, Any]],
    checkpoint_id: str,
) -> dict[str, Any] | None:
    """Run the untrained dev network when torch is installed; otherwise None.

    Any failure falls through to the deterministic stub, so serving never
    crashes without weights.
    """
    try:
        import torch  # noqa: F401
    except ImportError:
        return None

    try:
        from kane.model.untrained import run_untrained_forward
    except ImportError:
        return None

    try:
        return run_untrained_forward(
            state=request_state, questions=question_map, checkpoint=checkpoint_id
        )
    except Exception:
        return None


def produce_answers(
    request_state: Any,
    question_map: Mapping[str, Mapping[str, Any]],
    checkpoint_id: str,
) -> dict[str, Any]:
    """Produce answers with the untrained dev network when torch is installed, or a deterministic stub otherwise."""
    network_answers = try_network_answers(request_state, question_map, checkpoint_id)
    if network_answers is not None:
        # Backfill confidence on choice/score answers if the model left it out.
        return attach_certainty(network_answers)
    return fallback_answers(request_state, question_map)


def attach_certainty(answer_map: Mapping[str, Any]) -> dict[str, Any]:
    completed: dict[str, Any] = {}
    for question_id, answer_payload in answer_map.items():
        answer = dict(answer_payload)
        if answer.get("type") == "choice" and "confidence" not in answer:
            probability_map = answer.get("probabilities") or {}
            answer["confidence"] = float(certainty(list(probability_map.values())))
        elif answer.get("type") == "score" and "confidence" not in answer:
            probability_map = answer.get("probabilities") or {}
            # Probability keys may be stringified level indices
            simplex_values = [float(probability_map[level_key]) for level_key in sorted(probability_map, key=lambda x: int(x))]
            answer["confidence"] = float(certainty(simplex_values))
        completed[question_id] = answer
    return completed
