"""Local forward pass with an untrained network when no checkpoint is loaded."""

from __future__ import annotations

import hashlib
import json
from typing import Any, Mapping

import torch

from kane.eval.metrics import certainty as certainty_fn
from kane.model.config import DEV_ARCH
from kane.model.kane import DecisionModel

# Lazily create one dev-sized network with random weights and a fixed seed.
DEV_NETWORK: DecisionModel | None = None


def get_dev_network() -> DecisionModel:
    global DEV_NETWORK
    if DEV_NETWORK is None:
        torch.manual_seed(0)
        DEV_NETWORK = DecisionModel(DEV_ARCH)
        DEV_NETWORK.eval()
    return DEV_NETWORK


def _stringify(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        payload = {option_count: v for option_count, v in state.items() if option_count != "images"}
        return json.dumps(payload, sort_keys=True, default=str)
    try:
        return json.dumps(state, sort_keys=True, default=str)
    except TypeError:
        return repr(state)


def hashed_token_ids(state_text: str, vocab_entries: int, max_len: int = 32) -> torch.Tensor:
    """Derive deterministic pseudo-token ids from text without an external tokenizer."""
    digest = hashlib.sha256(state_text.encode("utf-8")).digest()
    ids: list[int] = []
    # Extend the digest stream until enough token ids are available.
    blob = digest
    while len(ids) < max_len:
        for question_index in range(0, len(blob) - 1, 2):
            ids.append(int.from_bytes(blob[question_index : question_index + 2], "big") % vocab_entries)
            if len(ids) >= max_len:
                break
        blob = hashlib.sha256(blob).digest()
    return torch.tensor([ids], dtype=torch.long)


def hashed_option_vectors(option_names: list[str], width: int) -> torch.Tensor:
    """Hash option names into vectors with shape [1, K, D]."""
    rows: list[torch.Tensor] = []
    for name in option_names:
        h = hashlib.sha256(name.encode("utf-8")).digest()
        vals = [
            ((h[question_index % len(h)] / 255.0) * 2.0 - 1.0) * 0.1 for question_index in range(width)
        ]
        rows.append(torch.tensor(vals, dtype=torch.float32))
    return torch.stack(rows, dim=0).unsqueeze(0)  # Stacked option vectors have shape [1, K, D].


@torch.no_grad()
def run_untrained_forward(
    *,
    state: Any,
    questions: Mapping[str, Mapping[str, Any]],
    checkpoint: str = "kane-untrained-local-text",
) -> dict[str, Any]:
    """Run the dev-sized network once and map its outputs to noul, choice, and score answers."""
    del checkpoint  # The untrained smoke path does not use the checkpoint id for weights.
    model = get_dev_network()
    cfg = model.config
    hidden_size = cfg.width
    state_text = _stringify(state)
    token_ids = hashed_token_ids(state_text, cfg.vocab_entries, max_len=min(32, cfg.context_cap))

    binary_ids: list[str] = []
    choice_question_ids: list[str] = []
    choice_option_names: list[list[str]] = []
    score_question_ids: list[str] = []
    score_level_lists: list[list[Any]] = []

    for question_id, q in questions.items():
        qtype = q["type"]
        if qtype == "noul":
            binary_ids.append(question_id)
        elif qtype == "choice":
            choice_question_ids.append(question_id)
            choice_option_names.append(list(q["criteria"].keys()))
        elif qtype == "score":
            score_question_ids.append(question_id)
            score_level_lists.append(list(q["criteria"]))
        else:
            raise ValueError(f"unknown question type {qtype!r}")

    model_kwargs: dict[str, Any] = {"force_full": True}
    if binary_ids:
        model_kwargs["noul_count"] = len(binary_ids)

    if choice_question_ids:
        # Pad every choice question to a common K for one batched tensor.
        max_options = max(len(n) for n in choice_option_names)
        option_tensor = torch.zeros(1, len(choice_question_ids), max_options, hidden_size)
        option_valid = torch.zeros(1, len(choice_question_ids), max_options, dtype=torch.bool)
        for question_index, option_names in enumerate(choice_option_names):
            option_vector = hashed_option_vectors(option_names, hidden_size)  # The hashed option vectors have shape [1, K, D].
            option_count = len(option_names)
            option_tensor[0, question_index, :option_count] = option_vector[0]
            option_valid[0, question_index, :option_count] = True
        model_kwargs["choice_options"] = option_tensor
        model_kwargs["choice_mask"] = option_valid

    if score_question_ids:
        # Use one L per batch, taking the maximum level count and treating criteria as padded.
        max_levels_in_batch = max(len(lv) for lv in score_level_lists)
        model_kwargs["score_count"] = len(score_question_ids)
        model_kwargs["score_n_levels"] = max_levels_in_batch

    model_output = model(token_ids, **model_kwargs)
    answer_map: dict[str, Any] = {}

    if binary_ids and model_output.noul is not None:
        for question_index, question_id in enumerate(binary_ids):
            answer_map[question_id] = {"type": "noul", "noul": float(model_output.noul[0, question_index].item())}

    if choice_question_ids and model_output.choice is not None:
        for question_index, question_id in enumerate(choice_question_ids):
            option_names = choice_option_names[question_index]
            option_count = len(option_names)
            simplex = model_output.choice[0, question_index, :option_count].tolist()
            # Renormalize to compensate for zeros introduced by padding masks.
            normalizer = sum(simplex) or 1.0
            simplex = [p / normalizer for p in simplex]
            probability_map = {n: float(p) for n, p in zip(option_names, simplex, strict=True)}
            top_option = max(probability_map, key=probability_map.get)  # type: ignore[arg-type]
            answer_map[question_id] = {
                "type": "choice",
                "choice": top_option,
                "probabilities": probability_map,
                "confidence": float(certainty_fn(simplex)),
            }

    if score_question_ids and model_output.score is not None:
        for question_index, question_id in enumerate(score_question_ids):
            levels = score_level_lists[question_index]
            level_count = len(levels)
            simplex = model_output.score[0, question_index, :level_count].tolist()
            normalizer = sum(simplex) or 1.0
            simplex = [p / normalizer for p in simplex]
            expected_level = sum(level_index * simplex[level_index] for level_index in range(level_count))
            answer_map[question_id] = {
                "type": "score",
                "score": float(expected_level),
                "legend": list(levels),
                "probabilities": {str(level_index): float(simplex[level_index]) for level_index in range(level_count)},
                "confidence": float(certainty_fn(simplex)),
            }

    return answer_map
