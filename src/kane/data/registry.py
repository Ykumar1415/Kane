"""Corpus registry of human-labeled public sets only; no model-written labels."""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Literal

from kane.data.schema import QuestionKind


class CorpusUse(str, Enum):
    """How a corpus takes part in the data mix."""

    TRAIN_POOL = "train_mix"
    """Eligible for the fitting mix (subject to split resolutions)."""

    HOLDOUT = "holdout"
    """Entirely held out; never in training. Opened once for evaluation."""

    VISION_POOL = "vision_train"
    """Used only when building the vision checkpoint."""

    PROBE = "probe"
    """Synthetic / compiled probe (not a HF download target for training)."""


ModalityKind = Literal["text", "vision"]


@dataclass(frozen=True, slots=True)
class CorpusEntry:
    """Catalog entry describing an allowed human-labeled corpus."""

    id: str
    """Stable registry key (usually the HF dataset id)."""

    hf_id: str | None
    """Hugging Face dataset id when streamable; None for local/compiled probes."""

    role: CorpusUse
    primitives: frozenset[QuestionKind]
    description: str
    modality: ModalityKind = "text"
    #: Official / HF split names allowed into the training mix.
    train_mix_hf_splits: frozenset[str] = frozenset({"train"})
    #: Official splits that must never be used to select checkpoints.
    not_for_selection: frozenset[str] = field(default_factory=frozenset)
    #: The entire corpus is held out, not in training; mirrors role=HOLDOUT.
    entirely_held_out: bool = False
    soft_labels: bool = False
    #: High-cardinality choice, e.g. BANKING77 with k=77.
    high_k: bool = False
    notes: str = ""


def choice_kinds(*extra_kinds: QuestionKind) -> frozenset[QuestionKind]:
    return frozenset((QuestionKind.CHOICE, *extra_kinds))


def noul_kinds(*extra_kinds: QuestionKind) -> frozenset[QuestionKind]:
    return frozenset((QuestionKind.NOUL, *extra_kinds))


def score_kinds(*extra_kinds: QuestionKind) -> frozenset[QuestionKind]:
    return frozenset((QuestionKind.SCORE, *extra_kinds))


def build_catalog() -> dict[str, CorpusEntry]:
    """Human-labeled catalog from docs/data.md, with no model-written labels."""
    catalog_entries: list[CorpusEntry] = [
        CorpusEntry(
            id="AmazonScience/massive",
            hf_id="SetFit/amazon_massive_intent_en-US",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="51 languages, 60 intents",
            notes=(
                "Languages not in the train split are held out and opened once. "
                "hf_id points at the SetFit parquet mirror (AmazonScience/massive "
                "dataset scripts are no longer supported on recent datasets)."
            ),
        ),
        CorpusEntry(
            id="clinc_oos",
            hf_id="clinc/clinc_oos",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="CLINC-150 in-scope plus out-of-scope",
        ),
        CorpusEntry(
            id="Tobi-Bueck/customer-support-tickets",
            hf_id="Tobi-Bueck/customer-support-tickets",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="Ticket labels",
        ),
        CorpusEntry(
            id="PolyAI/banking77",
            hf_id="mteb/banking77",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="13_083 queries, 77 intents; TRAIN split only for fitting",
            train_mix_hf_splits=frozenset({"train"}),
            not_for_selection=frozenset({"test"}),
            high_k=True,
            notes=(
                "BANKING77 train teaches k=77. BANKING77 official test (3080) "
                "is not used to select checkpoints; opened once as holdout. "
                "hf_id is the mteb parquet mirror (PolyAI/banking77 scripts "
                "unsupported on recent datasets); labels align with the "
                "official 77 intent names attached in code."
            ),
        ),
        CorpusEntry(
            id="google/boolq",
            hf_id="google/boolq",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="yes/no",
        ),
        CorpusEntry(
            id="nyu-mll/multi_nli",
            hf_id="nyu-mll/multi_nli",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="NLI",
            train_mix_hf_splits=frozenset({"train"}),
        ),
        CorpusEntry(
            id="xnli",
            hf_id="facebook/xnli",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="cross-lingual NLI",
            notes="Languages not in the train split are held out and opened once.",
        ),
        CorpusEntry(
            id="facebook/anli",
            hf_id="facebook/anli",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="adversarial NLI rounds 1–3",
        ),
        CorpusEntry(
            id="fever",
            hf_id="copenlu/fever_gold_evidence",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="supported / refuted / not-enough-info",
            notes=(
                "hf_id is a parquet FEVER mirror; the legacy fever dataset "
                "script is unsupported on recent datasets."
            ),
        ),
        CorpusEntry(
            id="google-research-datasets/go_emotions",
            hf_id="google-research-datasets/go_emotions",
            role=CorpusUse.TRAIN_POOL,
            primitives=choice_kinds(),
            description="28 emotions, multi-annotator",
            soft_labels=True,
        ),
        CorpusEntry(
            id="google/civil_comments",
            hf_id="google/civil_comments",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(QuestionKind.SCORE),
            description="toxicity",
        ),
        CorpusEntry(
            id="deepset/prompt-injections",
            hf_id="deepset/prompt-injections",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="injection detect",
            not_for_selection=frozenset({"test"}),
            notes="prompt-injections test (n=116) opened once; not for selection.",
        ),
        CorpusEntry(
            id="lmsys/toxic-chat",
            hf_id="lmsys/toxic-chat",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="toxicity",
            not_for_selection=frozenset({"test"}),
            notes="toxic-chat test opened once; not for selection.",
        ),
        CorpusEntry(
            id="zefang-liu/phishing-email-dataset",
            hf_id="zefang-liu/phishing-email-dataset",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="phishing",
        ),
        CorpusEntry(
            id="SetFit/enron_spam",
            hf_id="SetFit/enron_spam",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="spam",
        ),
        CorpusEntry(
            id="nvidia/HelpSteer2",
            hf_id="nvidia/HelpSteer2",
            role=CorpusUse.TRAIN_POOL,
            primitives=score_kinds(),
            description="five axes 0–4",
        ),
        CorpusEntry(
            id="SetFit/sst5",
            hf_id="SetFit/sst5",
            role=CorpusUse.TRAIN_POOL,
            primitives=score_kinds(),
            description="SST-5 ordinal; TRAIN split only in the mix",
            train_mix_hf_splits=frozenset({"train"}),
            not_for_selection=frozenset({"test"}),
            notes=(
                "SST-5 train is in the mix so the ordinal head sees five levels. "
                "SST-5 test is not used to select checkpoints."
            ),
        ),
        CorpusEntry(
            id="microsoft/ms_marco",
            hf_id="microsoft/ms_marco",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(),
            description="binary passage relevance",
        ),
        CorpusEntry(
            id="pfb30/multi_woz_2_2",
            hf_id="pfb30/multi_woz_2_2",
            role=CorpusUse.TRAIN_POOL,
            primitives=noul_kinds(QuestionKind.SCORE),
            description=(
                "label = verified goal success at dialogue end; prefixes are states"
            ),
        ),
        CorpusEntry(
            id="compiled-knowledge-quiz",
            hf_id=None,
            role=CorpusUse.PROBE,
            primitives=noul_kinds(QuestionKind.CHOICE),
            description=(
                "short public facts; dated holdout whose answer exists only "
                "in a passage in the state"
            ),
            train_mix_hf_splits=frozenset(),
            notes="Compiled locally. Dated fact holdout opened once.",
        ),
        CorpusEntry(
            id="long-document-probe",
            hf_id=None,
            role=CorpusUse.PROBE,
            primitives=noul_kinds(),
            description=(
                "rare string at start / middle / end of a pad, and the pad "
                "without it; label = presence"
            ),
            train_mix_hf_splits=frozenset(),
        ),
        # Entire-corpus holdout entries
        CorpusEntry(
            id="dair-ai/emotion",
            hf_id="dair-ai/emotion",
            role=CorpusUse.HOLDOUT,
            primitives=choice_kinds(),
            description="entirely held out (not in training)",
            train_mix_hf_splits=frozenset(),
            entirely_held_out=True,
            notes="dair-ai/emotion is entirely held out; not in the training mix.",
        ),
        # Vision entries, used by the vision checkpoint only
        CorpusEntry(
            id="FUNSD",
            hf_id="nielsr/funsd",
            role=CorpusUse.VISION_POOL,
            primitives=choice_kinds(),
            description="Form page image. Choice: field present or not; language.",
            modality="vision",
            notes="Vision checkpoint only.",
        ),
        CorpusEntry(
            id="DocVQA",
            hf_id="HuggingFaceM4/DocumentVQA",
            role=CorpusUse.VISION_POOL,
            primitives=choice_kinds(),
            description=(
                "Page image plus a closed-label question. Answer is a short "
                "option list, not a generated span."
            ),
            modality="vision",
            notes="Vision checkpoint only.",
        ),
        CorpusEntry(
            id="Rico",
            hf_id="rico",
            role=CorpusUse.VISION_POOL,
            primitives=choice_kinds(),
            description="UI state. Choice of the next action from a short menu.",
            modality="vision",
            notes="Vision checkpoint only. Listed corpus; no model-written labels.",
        ),
    ]
    catalog = {entry.id: entry for entry in catalog_entries}
    # Friendly aliases used by docs and tests.
    catalog["MASSIVE"] = catalog["AmazonScience/massive"]
    catalog["BANKING77"] = catalog["PolyAI/banking77"]
    catalog["BoolQ"] = catalog["google/boolq"]
    catalog["SST-5"] = catalog["SetFit/sst5"]
    catalog["sst5"] = catalog["SetFit/sst5"]
    return catalog


CORPUS_CATALOG: dict[str, CorpusEntry] = build_catalog()


def lookup_corpus(corpus_name: str) -> CorpusEntry:
    """Look up a corpus by its registry id or alias."""
    try:
        return CORPUS_CATALOG[corpus_name]
    except KeyError as exc:
        raise KeyError(
            f"unknown corpus {corpus_name!r}; known ids include "
            f"{sorted({s.id for s in CORPUS_CATALOG.values()})}"
        ) from exc


def training_corpora() -> list[CorpusEntry]:
    """Unique CorpusEntry objects eligible for the text training mix."""
    seen_ids: set[str] = set()
    matching: list[CorpusEntry] = []
    for entry in CORPUS_CATALOG.values():
        if entry.id in seen_ids:
            continue
        seen_ids.add(entry.id)
        if entry.role is CorpusUse.TRAIN_POOL and not entry.entirely_held_out:
            matching.append(entry)
    return matching


def is_holdout(corpus_name: str) -> bool:
    """True when the corpus, or its documented test split policy, is a holdout."""
    entry = lookup_corpus(corpus_name)
    return entry.entirely_held_out or entry.role is CorpusUse.HOLDOUT


def allows_training_split(corpus_name: str, dataset_split: str) -> bool:
    """Whether an official HF split may enter this corpus's fitting mix."""
    entry = lookup_corpus(corpus_name)
    if entry.entirely_held_out or entry.role is CorpusUse.HOLDOUT:
        return False
    if entry.role is not CorpusUse.TRAIN_POOL:
        return False
    return dataset_split in entry.train_mix_hf_splits


def usable_for_selection(corpus_name: str, dataset_split: str) -> bool:
    """False for documented not-for-selection splits, such as SST-5/BANKING77 test."""
    entry = lookup_corpus(corpus_name)
    if dataset_split in entry.not_for_selection:
        return False
    if entry.entirely_held_out:
        return False
    return True
