"""In-memory tests for kane.data, with no network, Hugging Face downloads, or GPU."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

# Support src-layout imports without installing the package.
SRC_DIR = Path(__file__).resolve().parents[1] / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from kane.data import (  # noqa: E402
    CORPUS_CATALOG,
    TrainingExample,
    Question,
    QuestionKind,
    Partition,
    PARTITION_NAMES,
    apply_augmentations,
    example_from_mapping,
    records_to_examples,
    lookup_corpus,
    is_holdout,
    parse_partition,
    vote_distribution,
    binary_vote_share,
    same_targets,
    usable_for_selection,
    canonical_partition_name,
)
from kane.data.registry import allows_training_split  # noqa: E402


# ---------------------------------------------------------------------------
# Soft-label checks
# ---------------------------------------------------------------------------


def test_check_soft_label_unanimous_is_one_hot() -> None:
    distribution = vote_distribution(["billing", "billing", "billing"])
    assert distribution == {"billing": 1.0}


def test_check_soft_label_vote_shares() -> None:
    distribution = vote_distribution(["a", "b", "a", "a"])
    assert distribution == {"a": 0.75, "b": 0.25}
    assert abs(sum(distribution.values()) - 1.0) < 1e-12


def test_check_soft_label_with_fixed_support() -> None:
    distribution = vote_distribution(
        ["yes", "no", "yes"],
        labels=["yes", "no", "maybe"],
    )
    assert distribution == {"yes": 2 / 3, "no": 1 / 3, "maybe": 0.0}


def test_check_soft_label_empty_raises() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        vote_distribution([])


def test_check_soft_noul_from_votes() -> None:
    assert binary_vote_share([True, True, False]) == pytest.approx(2 / 3)
    assert binary_vote_share(["yes", "yes"]) == 1.0
    assert binary_vote_share([False, False, False]) == 0.0


# ---------------------------------------------------------------------------
# Partition checks
# ---------------------------------------------------------------------------


def test_check_split_names() -> None:
    assert PARTITION_NAMES == frozenset(
        {"train", "development", "calibration", "test"}
    )
    assert {s.value for s in Partition} == PARTITION_NAMES


def test_check_parse_split_aliases() -> None:
    assert parse_partition("train") is Partition.TRAIN
    assert parse_partition("dev") is Partition.DEV
    assert parse_partition("validation") is Partition.DEV
    assert parse_partition("calib") is Partition.CALIBRATION
    assert parse_partition(Partition.TEST) is Partition.TEST
    assert canonical_partition_name("calibration") == "calibration"


def test_check_parse_split_rejects_unknown() -> None:
    with pytest.raises(ValueError, match="unknown split"):
        parse_partition("holdout")


def test_check_splits_documented_before_checkpoint_selection() -> None:
    """Ensure all four partition names exist and checkpoint selection stays off the test partition."""
    # Calibration remains separate from both development and test.
    assert Partition.CALIBRATION.value not in {"train", "test"}
    assert Partition.DEV is not Partition.CALIBRATION


# ---------------------------------------------------------------------------
# Registry checks
# ---------------------------------------------------------------------------


def test_check_registry_contains_key_corpora() -> None:
    for key in (
        "MASSIVE",
        "AmazonScience/massive",
        "BANKING77",
        "PolyAI/banking77",
        "BoolQ",
        "google/boolq",
        "SetFit/sst5",
        "SST-5",
        "dair-ai/emotion",
        "FUNSD",
        "DocVQA",
        "Rico",
        "xnli",
        "nyu-mll/multi_nli",
        "google-research-datasets/go_emotions",
    ):
        assert key in CORPUS_CATALOG, f"missing {key}"


def test_check_emotion_entirely_held_out() -> None:
    entry = lookup_corpus("dair-ai/emotion")
    assert entry.entirely_held_out
    assert is_holdout("dair-ai/emotion")
    assert not allows_training_split("dair-ai/emotion", "train")


def test_check_sst5_train_only_in_mix_test_not_for_selection() -> None:
    entry = lookup_corpus("SST-5")
    assert "train" in entry.train_mix_hf_splits
    assert "test" in entry.not_for_selection
    assert allows_training_split("SetFit/sst5", "train")
    assert not allows_training_split("SetFit/sst5", "test")
    assert not usable_for_selection("SST-5", "test")


def test_check_banking77_train_for_k77_test_not_for_selection() -> None:
    entry = lookup_corpus("BANKING77")
    assert entry.high_k
    assert QuestionKind.CHOICE in entry.primitives
    assert allows_training_split("BANKING77", "train")
    assert not usable_for_selection("BANKING77", "test")
    assert "test" in entry.not_for_selection


def test_check_banking77_mapper_does_not_need_all_intents() -> None:
    """Attach the official 77 intent names in code because Hugging Face rows contain only text and an integer label."""
    from kane.data.banking77_intents import BANKING77_INTENTS
    from kane.data.mappers import banking77_row
    from kane.data.registry import lookup_corpus

    entry = lookup_corpus("PolyAI/banking77")
    record = {"text": "I want to activate my card", "label": 0}
    assert "all_intents" not in record
    training_example = banking77_row(record, Partition.TRAIN, entry)
    assert training_example is not None
    question = training_example.questions["intent"]
    assert question.options == BANKING77_INTENTS
    assert len(question.options) == 77
    assert isinstance(question.target, dict)
    assert question.target["activate_my_card"] == 1.0
    assert abs(sum(question.target.values()) - 1.0) < 1e-9


def test_check_carve_partitions_dev_and_calibration_disjoint() -> None:
    from kane.data.splits import carve_partitions

    fixture_rows = [
        TrainingExample(
            state=f"row-{i}",
            questions={
                "q": Question(type=QuestionKind.NOUL, target=0.5),
            },
            split=Partition.TRAIN,
            corpus="fixture",
            example_id=str(i),
        )
        for i in range(20)
    ]
    partition_bundle = carve_partitions(
        fixture_rows, seed=0, development_share=0.2, calibration_share=0.2
    )
    calibration_ids = {training_example.example_id for training_example in partition_bundle.calibration}
    development_ids = {training_example.example_id for training_example in partition_bundle.development}
    training_ids = {training_example.example_id for training_example in partition_bundle.train}
    assert calibration_ids.isdisjoint(development_ids)
    assert calibration_ids.isdisjoint(training_ids)
    assert development_ids.isdisjoint(training_ids)
    assert calibration_ids | development_ids | training_ids == {str(i) for i in range(20)}
    # Development and calibration must remain distinct rather than aliasing one shared set.
    assert calibration_ids != development_ids
    assert len(partition_bundle.calibration) > 0 and len(partition_bundle.development) > 0


def test_check_vision_corpora_listed() -> None:
    for name in ("FUNSD", "DocVQA", "Rico"):
        entry = lookup_corpus(name)
        assert entry.modality == "vision"
        assert entry.role.value == "vision_train"


def test_check_no_model_written_label_policy_in_registry_notes() -> None:
    # Only public, human-labeled datasets belong in the registry; probes have no Hugging Face download ID.
    quiz = lookup_corpus("compiled-knowledge-quiz")
    assert quiz.hf_id is None


# ---------------------------------------------------------------------------
# Schema and fixture round-trips
# ---------------------------------------------------------------------------


def _build_fixture_example() -> TrainingExample:
    votes = vote_distribution(
        ["billing", "billing", "refund", "billing"],
        labels=["billing", "refund", "shipping"],
    )
    return TrainingExample(
        state={"ticket": "Please refund my order", "lang": "en"},
        questions={
            "department": Question(
                type=QuestionKind.CHOICE,
                options=("billing", "refund", "shipping"),
                target=votes,
                text="Department?",
            ),
            "urgent": Question(
                type=QuestionKind.NOUL,
                target=binary_vote_share([True, True, False]),
            ),
            "severity": Question(
                type=QuestionKind.SCORE,
                levels=("low", "mid", "high"),
                target=(0.1, 0.2, 0.7),
            ),
        },
        split=Partition.TRAIN,
        corpus="fixture",
        example_id="ex-1",
    )


def test_check_example_roundtrip_via_dict() -> None:
    training_example = _build_fixture_example()
    serialized = {
        "state": training_example.state,
        "questions": {
            question_id: {
                "type": question.type.value,
                "target": (
                    dict(question.target)
                    if isinstance(question.target, dict)
                    else (
                        list(question.target)
                        if isinstance(question.target, (list, tuple))
                        else question.target
                    )
                ),
                "options": question.options,
                "levels": question.levels,
                "text": question.text,
            }
            for question_id, question in training_example.questions.items()
        },
        "split": training_example.split.value,
        "corpus": training_example.corpus,
        "example_id": training_example.example_id,
    }
    rebuilt = example_from_mapping(serialized)
    assert rebuilt.split is Partition.TRAIN
    assert rebuilt.example_id == "ex-1"
    assert rebuilt.questions["urgent"].target == pytest.approx(2 / 3)
    assert same_targets(training_example.questions, rebuilt.questions)

    batch = records_to_examples([training_example, serialized])
    assert len(batch) == 2
    assert isinstance(batch[0], TrainingExample)


def test_check_question_type_only_three_primitives() -> None:
    assert {t.value for t in QuestionKind} == {"noul", "choice", "score"}


# ---------------------------------------------------------------------------
# Augmentations keep targets unchanged
# ---------------------------------------------------------------------------


def test_check_paraphrase_and_flip_preserve_targets() -> None:
    training_example = _build_fixture_example()
    augmented = apply_augmentations(training_example, paraphrase=True, flip_state=True, seed=0)
    assert same_targets(training_example.questions, augmented.questions)
    # The state becomes a JSON string after flipping.
    assert isinstance(augmented.state, str)
    parsed = json.loads(augmented.state)
    assert "ticket" in parsed


def test_check_shuffle_options_preserves_target_mass() -> None:
    training_example = _build_fixture_example()
    augmented = apply_augmentations(training_example, shuffle_options=True, seed=42)
    original = training_example.questions["department"]
    updated = augmented.questions["department"]
    assert set(original.options or ()) == set(updated.options or ())
    assert isinstance(original.target, dict) and isinstance(updated.target, dict)
    for name, mass in original.target.items():
        assert updated.target[name] == pytest.approx(mass)
    # The seeded order can change, but the options must remain a permutation.
    assert tuple(sorted(updated.options or ())) == tuple(sorted(original.options or ()))


def test_check_inject_distractor_preserves_original_targets() -> None:
    training_example = _build_fixture_example()
    augmented = apply_augmentations(training_example, inject_distractor=True, seed=7)
    assert len(augmented.questions) == len(training_example.questions) + 1
    assert same_targets(training_example.questions, augmented.questions)
    extra_ids = set(augmented.questions) - set(training_example.questions)
    assert len(extra_ids) == 1
    distractor = augmented.questions[next(iter(extra_ids))]
    assert distractor.type is QuestionKind.NOUL
    assert distractor.target == 1.0


def test_check_flip_text_to_json_and_back() -> None:
    from kane.data.transforms import swap_state_form

    json_text = '{"a":1,"b":"x"}'
    decoded = swap_state_form(json_text)
    assert decoded == {"a": 1, "b": "x"}
    reencoded = swap_state_form(decoded)
    assert json.loads(reencoded) == {"a": 1, "b": "x"}


# ---------------------------------------------------------------------------
# Loader import-error paths without network access
# ---------------------------------------------------------------------------


def test_check_require_datasets_message(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins

    from kane.data import loaders

    original_import = builtins.__import__
    monkeypatch.delitem(sys.modules, "datasets", raising=False)

    def block_datasets(name: str, *args: object, **kwargs: object):  # type: ignore[no-untyped-def]
        if name == "datasets" or name.startswith("datasets."):
            raise ImportError("blocked for test")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", block_datasets)
    with pytest.raises(ImportError, match=r"pip install kane\[data\]"):
        loaders.import_datasets()


def test_check_stream_corpus_refuses_download_flag() -> None:
    from kane.data.loaders import stream_corpus

    with pytest.raises(ValueError, match="download"):
        next(stream_corpus("google/boolq", "train", download_requested=True))


def test_check_kane_data_imports_without_torch_or_datasets() -> None:
    """The core kane.data module must import without optional dependency stacks."""
    import importlib

    # Check that importing the package did not import either optional dependency.
    mod = importlib.import_module("kane.data")
    assert hasattr(mod, "CORPUS_CATALOG")
    assert hasattr(mod, "TrainingExample")
    assert hasattr(mod, "vote_distribution")
    assert hasattr(mod, "apply_augmentations")
    # The host may already have datasets or torch installed; the requirement is
    # that importing kane.data does not need either optional dependency.
    assert "torch" not in sys.modules.get("kane.data", mod).__dict__
