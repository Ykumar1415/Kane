"""Row → TrainingExample mappers for every text train-mix corpus in the registry.

Vision corpora stay registered but are not mapped for the text run.
Mappers never require network access at import time.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from kane.data.banking77_intents import BANKING77_INTENTS
from kane.data.labels import vote_distribution
from kane.data.registry import CorpusEntry
from kane.data.schema import TrainingExample, Question, QuestionKind, Partition

# ---------------------------------------------------------------------------
# Shared option and label tables
# ---------------------------------------------------------------------------

NLI_LABELS: tuple[str, ...] = ("entailment", "neutral", "contradiction")
FEVER_LABELS: tuple[str, ...] = ("SUPPORTS", "REFUTES", "NOT ENOUGH INFO")
SST5_LEVELS: tuple[str, ...] = ("0", "1", "2", "3", "4")
HELPSTEER_AXES: tuple[str, ...] = (
    "helpfulness",
    "correctness",
    "coherence",
    "complexity",
    "verbosity",
)
GOEMOTIONS_LABELS: tuple[str, ...] = (
    "admiration",
    "amusement",
    "anger",
    "annoyance",
    "approval",
    "caring",
    "confusion",
    "curiosity",
    "desire",
    "disappointment",
    "disapproval",
    "disgust",
    "embarrassment",
    "excitement",
    "fear",
    "gratitude",
    "grief",
    "joy",
    "love",
    "nervousness",
    "optimism",
    "pride",
    "realization",
    "relief",
    "remorse",
    "sadness",
    "surprise",
    "neutral",
)

CLINC_OOS_INTENTS: tuple[str, ...] | None = None  # populated lazily from row metadata when present

MASSIVE_INTENT_FALLBACK: tuple[str, ...] = tuple(f"intent_{i}" for i in range(60))


def _single_option_target(options: tuple[str, ...], label_name: str) -> dict[str, float]:
    if label_name not in options:
        raise ValueError(f"label {label_name!r} not in options")
    return {o: 1.0 if o == label_name else 0.0 for o in options}


def _single_level_target(levels: tuple[str, ...], level_index: int) -> tuple[float, ...]:
    return tuple(1.0 if i == level_index else 0.0 for i in range(len(levels)))


def _mapping_to_text(state: Any) -> str:
    if isinstance(state, str):
        return state
    if isinstance(state, Mapping):
        dialogue_lines = [f"{k}: {v}" for k, v in state.items()]
        return "\n".join(dialogue_lines)
    return str(state)


def _binary_target_from_label(raw_label: Any) -> float | None:
    if raw_label is None:
        return None
    if isinstance(raw_label, str):
        low = raw_label.strip().lower()
        if low in {"true", "yes", "1", "toxic", "spam", "phishing", "injection"}:
            return 1.0
        if low in {"false", "no", "0", "ham", "benign", "safe"}:
            return 0.0
        try:
            return 1.0 if float(low) >= 0.5 else 0.0
        except ValueError:
            return None
    if isinstance(raw_label, (int, float)):
        v = float(raw_label)
        if 0.0 <= v <= 1.0:
            return v
        return 1.0 if v > 0 else 0.0
    if isinstance(raw_label, bool):
        return 1.0 if raw_label else 0.0
    return None


# ---------------------------------------------------------------------------
# Per-corpus row mappers
# ---------------------------------------------------------------------------


def massive_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = row.get("utt", row.get("text", row.get("sentence")))
    intent_label = row.get("intent", row.get("label"))
    if text is None or intent_label is None:
        return None
    intent_names = row.get("intent_names") or row.get("all_intents")
    label_string = row.get("label_text")
    if intent_names and len(intent_names) >= 2:
        options = tuple(str(x) for x in intent_names)
    elif label_string is not None:
        # SetFit mirror: only a single label_text is present; build a stable
        # 2-way menu for smoke when the full intent catalog is absent from the
        # row. Expand with a generic "other" so k>=2 without all_intents.
        label_name = str(label_string)
        options = (label_name, "other_intent")
        return TrainingExample(
            state=str(text),
            questions={
                "intent": Question(
                    type=QuestionKind.CHOICE,
                    target=_single_option_target(options, label_name),
                    options=options,
                    text="Which intent?",
                )
            },
            split=split,
            corpus=spec.id,
            example_id=str(row["id"]) if "id" in row else None,
            meta={"locale": row.get("locale") or row.get("partition"), "soft": "one_hot_single_label"},
        )
    else:
        options = MASSIVE_INTENT_FALLBACK
    if isinstance(intent_label, int):
        if not 0 <= intent_label < len(options):
            return None
        label_name = options[intent_label]
    else:
        label_name = str(intent_label)
        if label_name not in options:
            options = options + (label_name,)
    return TrainingExample(
        state=str(text),
        questions={
            "intent": Question(
                type=QuestionKind.CHOICE,
                target=_single_option_target(options, label_name),
                options=options,
                text="Which intent?",
            )
        },
        split=split,
        corpus=spec.id,
        example_id=str(row["id"]) if "id" in row else None,
        meta={"locale": row.get("locale") or row.get("partition")},
    )


def clinc_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = row.get("text")
    intent_label = row.get("intent", row.get("label"))
    if text is None or intent_label is None:
        return None
    intent_names = row.get("intent_names") or row.get("all_intents")
    label_string = row.get("label_text")
    if intent_names and len(intent_names) >= 2:
        options = tuple(str(x) for x in intent_names)
        if isinstance(intent_label, int):
            if not 0 <= intent_label < len(options):
                return None
            label_name = options[intent_label]
        else:
            label_name = str(intent_label)
            if label_name not in options:
                options = options + (label_name,)
    elif label_string is not None:
        label_name = str(label_string)
        options = (label_name, "oos_or_other")
    elif isinstance(intent_label, str):
        label_name = intent_label
        options = (label_name, "oos_or_other")
    elif isinstance(intent_label, int):
        # With no catalog on the row, keep k small for smoke (a full 151-way menu needs feature names).
        label_name = f"intent_{intent_label}"
        options = (label_name, "oos_or_other")
    else:
        return None
    return TrainingExample(
        state=str(text),
        questions={
            "intent": Question(
                type=QuestionKind.CHOICE,
                target=_single_option_target(options, label_name),
                options=options,
                text="Which CLINC intent?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def support_ticket_row(
    row: dict[str, Any], split: Partition, spec: CorpusEntry
) -> TrainingExample | None:
    text = (
        row.get("body")
        or row.get("text")
        or row.get("ticket")
        or row.get("content")
        or row.get("description")
    )
    raw_label = row.get("queue") or row.get("label") or row.get("type") or row.get("category")
    if text is None or raw_label is None:
        return None
    intent_names = row.get("all_queues") or row.get("label_names") or row.get("all_intents")
    if intent_names and len(intent_names) >= 2:
        options = tuple(str(x) for x in intent_names)
    else:
        # Minimal binary/small support so a lone label still yields a choice target.
        label_s = str(raw_label)
        options = (label_s, f"other_than_{label_s}")
    if isinstance(raw_label, int):
        if not 0 <= raw_label < len(options):
            return None
        label_name = options[raw_label]
    else:
        label_name = str(raw_label)
        if label_name not in options:
            options = options + (label_name,)
    return TrainingExample(
        state=str(text),
        questions={
            "queue": Question(
                type=QuestionKind.CHOICE,
                target=_single_option_target(options, label_name),
                options=options,
                text="Which support queue?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def banking77_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    """BANKING77: HF rows contain ``text`` plus an integer ``label`` only.

    The official 77 intent names are attached in code. Do **not** require
    ``all_intents``; do not drop every row just because that column is absent.
    """
    text = row.get("text", row.get("query"))
    raw_label = row.get("label", row.get("intent"))
    if text is None or raw_label is None:
        return None
    options = BANKING77_INTENTS
    if "label_text" in row and row["label_text"] is not None:
        label_name = str(row["label_text"])
        if label_name not in options:
            # Tolerate alternate spellings by falling back to the label index when possible.
            if isinstance(raw_label, int) and 0 <= int(raw_label) < 77:
                label_name = options[int(raw_label)]
            else:
                return None
    elif isinstance(raw_label, int):
        if not 0 <= int(raw_label) < 77:
            return None
        label_name = options[int(raw_label)]
    else:
        label_name = str(raw_label)
        if label_name not in options:
            return None
    target = _single_option_target(options, label_name)
    return TrainingExample(
        state=str(text),
        questions={
            "intent": Question(
                type=QuestionKind.CHOICE,
                target=target,
                options=options,
                text="Which banking intent?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def boolq_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    passage_text = row.get("passage", "")
    question_text = row.get("question", "")
    raw_label = row.get("answer", row.get("label"))
    yes_mass = _binary_target_from_label(raw_label)
    if yes_mass is None:
        return None
    return TrainingExample(
        state={"passage": passage_text, "question": question_text},
        questions={
            "answer": Question(
                type=QuestionKind.NOUL,
                target=yes_mass,
                text=question_text or "Is the answer yes?",
            )
        },
        split=split,
        corpus=spec.id,
        example_id=str(row["id"]) if "id" in row else None,
    )


def mnli_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    premise_text = row.get("premise", row.get("sentence1"))
    hypothesis_text = row.get("hypothesis", row.get("sentence2"))
    raw_label = row.get("label")
    if premise_text is None or hypothesis_text is None or raw_label is None:
        return None
    if isinstance(raw_label, int) and raw_label < 0:
        return None
    if isinstance(raw_label, int):
        if not 0 <= raw_label < 3:
            return None
        label_name = NLI_LABELS[raw_label]
    else:
        label_name = str(raw_label).lower()
        aliases = {
            "entailment": "entailment",
            "neutral": "neutral",
            "contradiction": "contradiction",
        }
        label_name = aliases.get(label_name, label_name)
        if label_name not in NLI_LABELS:
            return None
    return TrainingExample(
        state={"premise": premise_text, "hypothesis": hypothesis_text},
        questions={
            "nli": Question(
                type=QuestionKind.CHOICE,
                target=_single_option_target(NLI_LABELS, label_name),
                options=NLI_LABELS,
                text="Premise–hypothesis relation?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def xnli_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    return mnli_row(row, split, spec)


def anli_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    return mnli_row(row, split, spec)


def fever_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    claim_text = row.get("claim", row.get("text"))
    raw_label = row.get("label")
    if claim_text is None or raw_label is None:
        return None
    if isinstance(raw_label, int):
        if not 0 <= raw_label < len(FEVER_LABELS):
            return None
        label_name = FEVER_LABELS[raw_label]
    else:
        image_bytes = str(raw_label).upper().replace(" ", "_")
        aliases = {
            "SUPPORTS": "SUPPORTS",
            "REFUTES": "REFUTES",
            "NOT_ENOUGH_INFO": "NOT ENOUGH INFO",
            "NOT ENOUGH INFO": "NOT ENOUGH INFO",
            "NEI": "NOT ENOUGH INFO",
        }
        label_name = aliases.get(image_bytes, aliases.get(str(raw_label).upper(), None))
        if label_name is None:
            return None
    return TrainingExample(
        state=str(claim_text),
        questions={
            "verdict": Question(
                type=QuestionKind.CHOICE,
                target=_single_option_target(FEVER_LABELS, label_name),
                options=FEVER_LABELS,
                text="FEVER verdict?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def go_emotions_row(
    row: dict[str, Any], split: Partition, spec: CorpusEntry
) -> TrainingExample | None:
    """GoEmotions soft targets.

    When the row carries annotator vote lists, π equals the vote shares.
    Otherwise, if the file has a single label, a one-hot is acceptable and is
    stated explicitly here. Multi-label presence lists are normalized to a
    simplex over the present labels.
    """
    text = row.get("text")
    if text is None:
        return None
    options = GOEMOTIONS_LABELS

    # Raw multi-annotator votes: a list of label-name lists or ints per rater.
    votes = row.get("votes") or row.get("annotator_labels")
    if votes and isinstance(votes, Sequence) and not isinstance(votes, (str, bytes)):
        flat_votes: list[str] = []
        for v in votes:
            if isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
                for item in v:
                    if isinstance(item, int) and 0 <= item < len(options):
                        flat_votes.append(options[item])
                    else:
                        flat_votes.append(str(item))
            elif isinstance(v, int) and 0 <= v < len(options):
                flat_votes.append(options[v])
            else:
                flat_votes.append(str(v))
        if flat_votes:
            target = vote_distribution(flat_votes, labels=list(options))
            return TrainingExample(
                state=str(text),
                questions={
                    "emotion": Question(
                        type=QuestionKind.CHOICE,
                        target=target,
                        options=options,
                        text="Emotion?",
                    )
                },
                split=split,
                corpus=spec.id,
                meta={"soft": "annotator_vote_shares"},
            )

    labels = row.get("labels", row.get("label"))
    if labels is None:
        return None

    # Single integer label → one-hot, because the file row has a single label.
    if isinstance(labels, int):
        if not 0 <= labels < len(options):
            return None
        # One-hot only because this file row has one label, not vote shares.
        target = _single_option_target(options, options[labels])
        return TrainingExample(
            state=str(text),
            questions={
                "emotion": Question(
                    type=QuestionKind.CHOICE,
                    target=target,
                    options=options,
                    text="Emotion?",
                )
            },
            split=split,
            corpus=spec.id,
            meta={"soft": "one_hot_single_label"},
        )

    if isinstance(labels, str):
        if labels not in options:
            return None
        # One-hot only because this file row has one label, not vote shares.
        target = _single_option_target(options, labels)
        return TrainingExample(
            state=str(text),
            questions={
                "emotion": Question(
                    type=QuestionKind.CHOICE,
                    target=target,
                    options=options,
                    text="Emotion?",
                )
            },
            split=split,
            corpus=spec.id,
            meta={"soft": "one_hot_single_label"},
        )

    if isinstance(labels, Sequence):
        present_labels: list[str] = []
        for item in labels:
            if isinstance(item, int) and 0 <= item < len(options):
                present_labels.append(options[item])
            else:
                s = str(item)
                if s in options:
                    present_labels.append(s)
        if not present_labels:
            return None
        if len(present_labels) == 1:
            # One-hot only because this file row carries a single label.
            target = _single_option_target(options, present_labels[0])
            soft_kind = "one_hot_single_label"
        else:
            # Multi-label presence → equal mass over present emotions (this
            # config has no rater vote column); still a simplex over full support.
            target = vote_distribution(present_labels, labels=list(options))
            soft_kind = "multi_label_equal_mass"
        return TrainingExample(
            state=str(text),
            questions={
                "emotion": Question(
                    type=QuestionKind.CHOICE,
                    target=target,
                    options=options,
                    text="Emotion?",
                )
            },
            split=split,
            corpus=spec.id,
            meta={"soft": soft_kind},
        )
    return None


def civil_comments_row(
    row: dict[str, Any], split: Partition, spec: CorpusEntry
) -> TrainingExample | None:
    text = row.get("text", row.get("comment_text"))
    tox = row.get("toxicity", row.get("target", row.get("label")))
    if text is None or tox is None:
        return None
    try:
        score = float(tox)
    except (TypeError, ValueError):
        return None
    score = min(1.0, max(0.0, score))
    # Noul target is P(toxic); the score target uses five bins over [0,1].
    levels = SST5_LEVELS
    level_index = min(4, int(score * 5)) if score < 1.0 else 4
    return TrainingExample(
        state=str(text),
        questions={
            "toxic": Question(
                type=QuestionKind.NOUL,
                target=score,
                text="Is this comment toxic?",
            ),
            "toxicity_level": Question(
                type=QuestionKind.SCORE,
                target=_single_level_target(levels, level_index),
                levels=levels,
                text="Toxicity level (low → high)",
            ),
        },
        split=split,
        corpus=spec.id,
    )


def prompt_injection_row(
    row: dict[str, Any], split: Partition, spec: CorpusEntry
) -> TrainingExample | None:
    text = row.get("text", row.get("prompt"))
    raw_label = row.get("label", row.get("injection"))
    yes_mass = _binary_target_from_label(raw_label)
    if text is None or yes_mass is None:
        return None
    return TrainingExample(
        state=str(text),
        questions={
            "injection": Question(
                type=QuestionKind.NOUL,
                target=yes_mass,
                text="Is this a prompt injection?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def toxic_chat_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = row.get("user_input") or row.get("text") or row.get("conversation")
    raw_label = row.get("toxicity")
    if raw_label is None:
        raw_label = row.get("label")
    yes_mass = _binary_target_from_label(raw_label)
    if text is None or yes_mass is None:
        return None
    return TrainingExample(
        state=str(text),
        questions={
            "toxic": Question(
                type=QuestionKind.NOUL,
                target=yes_mass,
                text="Is this chat toxic?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def phishing_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = (
        row.get("Email Text")
        or row.get("text")
        or row.get("email")
        or row.get("body")
        or row.get("content")
    )
    raw_label = row.get("Email Type") or row.get("label") or row.get("type")
    if text is None or raw_label is None:
        return None
    if isinstance(raw_label, str):
        low = raw_label.lower()
        yes_mass = 1.0 if "phish" in low else 0.0
    else:
        yes_mass = _binary_target_from_label(raw_label)
        if yes_mass is None:
            return None
    return TrainingExample(
        state=str(text),
        questions={
            "phishing": Question(
                type=QuestionKind.NOUL,
                target=yes_mass,
                text="Is this a phishing email?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def enron_spam_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = row.get("text") or row.get("email") or row.get("message")
    raw_label = row.get("label") or row.get("label_text")
    yes_mass = _binary_target_from_label(raw_label)
    if text is None or yes_mass is None:
        # SetFit/enron_spam often pairs label 0/1 with text
        if text is not None and isinstance(raw_label, str) and "spam" in raw_label.lower():
            yes_mass = 1.0
        elif text is not None and isinstance(raw_label, str):
            yes_mass = 0.0
        else:
            return None
    return TrainingExample(
        state=str(text),
        questions={
            "spam": Question(
                type=QuestionKind.NOUL,
                target=float(yes_mass),
                text="Is this email spam?",
            )
        },
        split=split,
        corpus=spec.id,
    )


def helpsteer_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    prompt_text = row.get("prompt", "")
    response_text = row.get("response", "")
    if not prompt_text and not response_text:
        return None
    questions: dict[str, Question] = {}
    for axis_name in HELPSTEER_AXES:
        if axis_name not in row or row[axis_name] is None:
            continue
        try:
            level_index = int(row[axis_name])
        except (TypeError, ValueError):
            continue
        if not 0 <= level_index <= 4:
            continue
        questions[axis_name] = Question(
            type=QuestionKind.SCORE,
            target=_single_level_target(SST5_LEVELS, level_index),
            levels=SST5_LEVELS,
            text=f"HelpSteer2 {axis_name} (0–4)",
        )
    if not questions:
        return None
    return TrainingExample(
        state={"prompt": prompt_text, "response": response_text},
        questions=questions,
        split=split,
        corpus=spec.id,
    )


def sst5_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    text = row.get("text", row.get("sentence"))
    raw_label = row.get("label")
    if text is None or raw_label is None:
        return None
    level_index = int(raw_label)
    if not 0 <= level_index <= 4:
        return None
    return TrainingExample(
        state=str(text),
        questions={
            "sentiment": Question(
                type=QuestionKind.SCORE,
                target=_single_level_target(SST5_LEVELS, level_index),
                levels=SST5_LEVELS,
                text="Sentiment (very negative → very positive)",
            )
        },
        split=split,
        corpus=spec.id,
    )


def ms_marco_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    query_text = row.get("query") or row.get("question")
    if query_text is None:
        return None
    # passages may be a dict with is_selected / passage_text
    passage_payload = row.get("passages") or row.get("passage")
    if isinstance(passage_payload, Mapping):
        passage_texts = passage_payload.get("passage_text") or passage_payload.get("text") or []
        selection_flags = passage_payload.get("is_selected") or passage_payload.get("selected") or []
        if passage_texts and selection_flags:
            # One example per (query, passage) pair would explode; take the first
            # selected passage, or the first passage, for smoke.
            for passage_index, selection_flag in zip(passage_texts, selection_flags):
                yes_mass = 1.0 if int(selection_flag) > 0 else 0.0
                return TrainingExample(
                    state={"query": query_text, "passage": passage_index},
                    questions={
                        "relevant": Question(
                            type=QuestionKind.NOUL,
                            target=yes_mass,
                            text="Is the passage relevant?",
                        )
                    },
                    split=split,
                    corpus=spec.id,
                )
        if passage_texts:
            return TrainingExample(
                state={"query": query_text, "passage": passage_texts[0]},
                questions={
                    "relevant": Question(
                        type=QuestionKind.NOUL,
                        target=0.0,
                        text="Is the passage relevant?",
                    )
                },
                split=split,
                corpus=spec.id,
            )
    answer_payload = row.get("answers") or row.get("answer")
    if answer_payload is not None:
        yes_mass = 1.0 if answer_payload else 0.0
        return TrainingExample(
            state=str(query_text),
            questions={
                "has_answer": Question(
                    type=QuestionKind.NOUL,
                    target=yes_mass,
                    text="Does this query have an answer?",
                )
            },
            split=split,
            corpus=spec.id,
        )
    return None


def multi_woz_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    # Dialogue-level success and turns; the shape varies by config.
    dialogue_key = row.get("dialogue_id") or row.get("id")
    dialogue_turns = row.get("turns") or row.get("utterances") or row.get("dialogue")
    success_label = row.get("success") or row.get("goal_success") or row.get("label")
    if dialogue_turns is None and "text" in row:
        state = str(row["text"])
    elif isinstance(dialogue_turns, Sequence) and dialogue_turns:
        dialogue_lines: list[str] = []
        for passage_index in dialogue_turns:
            if isinstance(passage_index, Mapping):
                speaker_name = passage_index.get("speaker") or passage_index.get("role") or ""
                utterance_text = passage_index.get("utterance") or passage_index.get("text") or ""
                dialogue_lines.append(f"{speaker_name}: {utterance_text}".strip(": "))
            else:
                dialogue_lines.append(str(passage_index))
        state = "\n".join(dialogue_lines)
    else:
        return None
    yes_mass = _binary_target_from_label(success_label) if success_label is not None else 1.0
    if yes_mass is None:
        yes_mass = 1.0
    questions: dict[str, Question] = {
        "goal_success": Question(
            type=QuestionKind.NOUL,
            target=float(yes_mass),
            text="Was the dialogue goal successful?",
        )
    }
    # Add an optional ordinal progress score when present.
    progress_value = row.get("progress") or row.get("score")
    if progress_value is not None:
        try:
            level_index = min(4, max(0, int(float(progress_value))))
            questions["progress"] = Question(
                type=QuestionKind.SCORE,
                target=_single_level_target(SST5_LEVELS, level_index),
                levels=SST5_LEVELS,
                text="Dialogue progress (low → high)",
            )
        except (TypeError, ValueError):
            pass
    return TrainingExample(
        state=state,
        questions=questions,
        split=split,
        corpus=spec.id,
        example_id=str(dialogue_key) if dialogue_key is not None else None,
    )


def _coerce_image_bytes(image_payload: Any) -> bytes | None:
    if image_payload is None:
        return None
    if isinstance(image_payload, bytes):
        return image_payload
    if isinstance(image_payload, dict) and isinstance(image_payload.get("bytes"), bytes):
        return image_payload["bytes"]
    save_method = getattr(image_payload, "save", None)
    if callable(save_method):
        import io

        buffer = io.BytesIO()
        image_payload.save_method(buffer, format="PNG")
        return buffer.getvalue()
    return None


def funsd_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    """Form page. Noul: whether the page has a non-O NER tag. Human labels, closed question."""
    image_bytes = _coerce_image_bytes(row.get("image"))
    if image_bytes is None:
        return None
    tag_values = row.get("ner_tags") or row.get("labels") or []
    try:
        present_labels = any(int(tag) != 0 for tag in tag_values)
    except (TypeError, ValueError):
        present_labels = False
    return TrainingExample(
        state="form page",
        questions={
            "has_label": Question(
                type=QuestionKind.NOUL,
                target=1.0 if present_labels else 0.0,
                text="Does this page contain a labeled form field?",
            )
        },
        split=split,
        corpus=spec.id,
        images=(image_bytes,),
    )


def docvqa_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    """Page plus question. Noul: whether the human answer is numeric. Not a generated span."""
    image_bytes = _coerce_image_bytes(row.get("image"))
    if image_bytes is None:
        return None
    answer_payload = row.get("answers")
    text = ""
    if isinstance(answer_payload, dict):
        values = answer_payload.get("text") or []
        text = str(values[0]) if values else ""
    elif isinstance(answer_payload, list) and answer_payload:
        text = str(answer_payload[0])
    digit_text = text.replace(",", "").replace(".", "").replace(" ", "")
    is_numeric = bool(digit_text) and digit_text.isdigit()
    question_text = str(row.get("question") or "document question")
    return TrainingExample(
        state=question_text,
        questions={
            "numeric": Question(
                type=QuestionKind.NOUL,
                target=1.0 if is_numeric else 0.0,
                text="Is the answer a number?",
            )
        },
        split=split,
        corpus=spec.id,
        images=(image_bytes,),
    )


def rico_row(row: dict[str, Any], split: Partition, spec: CorpusEntry) -> TrainingExample | None:
    """UI screenshot. Noul from a human clickable/activity flag when the row carries one."""
    image_bytes = _coerce_image_bytes(row.get("image") or row.get("screenshot"))
    if image_bytes is None:
        return None
    flag_value = row.get("clickable")
    if flag_value is None:
        flag_value = row.get("is_clickable")
    if flag_value is None:
        return None
    return TrainingExample(
        state=str(row.get("activity_name") or row.get("label") or "ui screen"),
        questions={
            "clickable": Question(
                type=QuestionKind.NOUL,
                target=1.0 if bool(flag_value) else 0.0,
                text="Is the primary element clickable?",
            )
        },
        split=split,
        corpus=spec.id,
        images=(image_bytes,),
    )


# ---------------------------------------------------------------------------
# Registry-based dispatch
# ---------------------------------------------------------------------------

ROW_MAPPERS: dict[str, Any] = {
    "AmazonScience/massive": massive_row,
    "clinc_oos": clinc_row,
    "Tobi-Bueck/customer-support-tickets": support_ticket_row,
    "PolyAI/banking77": banking77_row,
    "google/boolq": boolq_row,
    "nyu-mll/multi_nli": mnli_row,
    "xnli": xnli_row,
    "facebook/anli": anli_row,
    "fever": fever_row,
    "google-research-datasets/go_emotions": go_emotions_row,
    "google/civil_comments": civil_comments_row,
    "deepset/prompt-injections": prompt_injection_row,
    "lmsys/toxic-chat": toxic_chat_row,
    "zefang-liu/phishing-email-dataset": phishing_row,
    "SetFit/enron_spam": enron_spam_row,
    "nvidia/HelpSteer2": helpsteer_row,
    "SetFit/sst5": sst5_row,
    "microsoft/ms_marco": ms_marco_row,
    "pfb30/multi_woz_2_2": multi_woz_row,
    "FUNSD": funsd_row,
    "DocVQA": docvqa_row,
    "Rico": rico_row,
}


def mapper_for(spec: CorpusEntry):
    """Return the built-in row mapper for a corpus, or raise NotImplementedError."""
    mapper_fn = ROW_MAPPERS.get(spec.id)
    if mapper_fn is None:
        raise NotImplementedError(
            f"no built-in row mapper for {spec.id!r}; vision/holdout/probe "
            "corpora are not part of the text train mix"
        )
    return mapper_fn


# Per-corpus HF load_dataset kwargs that differ (config / name).
DATASET_LOAD_ARGS: dict[str, dict[str, Any]] = {
    "AmazonScience/massive": {},  # SetFit mirror needs no config name
    "clinc_oos": {"name": "plus"},
    "xnli": {"name": "en"},
    "facebook/anli": {},
    "fever": {},
    "google-research-datasets/go_emotions": {"name": "simplified"},
    "microsoft/ms_marco": {"name": "v1.1"},
    "lmsys/toxic-chat": {"name": "toxicchat0124"},
}

# Prefer an HF split other than plain "train" while streaming.
SPLIT_OVERRIDES: dict[str, str] = {
    "facebook/anli": "train_r1",
}


__all__ = [
    "BANKING77_INTENTS",
    "ROW_MAPPERS",
    "DATASET_LOAD_ARGS",
    "SPLIT_OVERRIDES",
    "mapper_for",
    "banking77_row",
    "go_emotions_row",
    "boolq_row",
    "sst5_row",
]
