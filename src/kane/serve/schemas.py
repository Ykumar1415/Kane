"""Helpers for serve requests and responses (stdlib typing only)."""

from __future__ import annotations

import json
from typing import Any, Mapping, Sequence

MAX_CONTEXT_TOKENS = 32768


def approximate_token_count(payload_state: Any) -> int:
    """Rough token estimate used only to refuse oversized inputs.

    No real tokenizer ships with the package yet. We count whitespace-
    separated pieces of the textual payload and add a fixed budget per
    image entry. Requests past :data:`MAX_CONTEXT_TOKENS` are refused, not cropped.
    """
    image_count = 0
    text_fragments: list[str] = []

    if isinstance(payload_state, Mapping):
        state_payload = dict(payload_state)
        image_entries = state_payload.pop("images", None)
        if isinstance(image_entries, (list, tuple)):
            image_count = len(image_entries)
        elif image_entries is not None:
            image_count = 1
        text_fragments.append(_stringify(state_payload))
    elif isinstance(payload_state, (list, tuple)):
        # list[str] or mixed; only nested mappings contribute images
        for entry in payload_state:
            if isinstance(entry, Mapping) and "images" in entry:
                image_entries = entry.get("images")
                if isinstance(image_entries, (list, tuple)):
                    image_count += len(image_entries)
                elif image_entries is not None:
                    image_count += 1
                remaining_fields = {k: v for k, v in entry.items() if k != "images"}
                text_fragments.append(_stringify(remaining_fields))
            else:
                text_fragments.append(_stringify(entry))
    else:
        text_fragments.append(_stringify(payload_state))

    combined_text = " ".join(p for p in text_fragments if p)
    # Conservative floor: count whitespace tokens, or zero when empty
    whitespace_count = len(combined_text.split()) if combined_text.strip() else 0
    # Also charge about one token per 4 chars to catch long unspaced runs
    character_estimate = (len(combined_text) + 3) // 4 if combined_text else 0
    estimated_text_tokens = max(whitespace_count, character_estimate)
    # Fixed per-image budget (patch tokens); used only on the refusal path
    image_token_budget = image_count * 256
    return estimated_text_tokens + image_token_budget


def _stringify(item: Any) -> str:
    if item is None:
        return ""
    if isinstance(item, str):
        return item
    if isinstance(item, (int, float, bool)):
        return str(item)
    try:
        return json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
    except TypeError:
        return str(item)


def check_question_map(question_map: Any) -> dict[str, Any]:
    if not isinstance(question_map, Mapping) or len(question_map) == 0:
        raise ValueError("questions must be a non-empty map")
    validated: dict[str, Any] = {}
    for question_id, question_payload in question_map.items():
        if not isinstance(question_payload, Mapping):
            raise ValueError(f"question {question_id!r} must be an object")
        question_kind = question_payload.get("type")
        if question_kind not in ("noul", "choice", "score"):
            raise ValueError(
                f"question {question_id!r} type must be noul|choice|score, got {question_kind!r}"
            )
        if question_kind == "choice":
            criterion = question_payload.get("criteria")
            if not isinstance(criterion, Mapping) or len(criterion) < 2:
                raise ValueError(
                    f"choice {question_id!r} requires criteria map with 2..255 options"
                )
            if len(criterion) > 255:
                raise ValueError(f"choice {question_id!r} has more than 255 options")
        if question_kind == "score":
            criterion = question_payload.get("criteria")
            if not isinstance(criterion, Sequence) or isinstance(criterion, (str, bytes)):
                raise ValueError(f"score {question_id!r} requires ordered criteria list")
            if not (2 <= len(criterion) <= 10):
                raise ValueError(f"score {question_id!r} needs 2..10 levels, got {len(criterion)}")
        validated[str(question_id)] = dict(question_payload)
    return validated
