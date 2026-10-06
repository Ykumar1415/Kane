"""Smoke tests for the model that skip cleanly when torch is unavailable in core CI.

These tests require the optional train/model extra: ``pip install torch``.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from kane.model import (  # noqa: E402
    FULL_TEXT_ARCH,
    DEV_ARCH,
    ContextOverflowError,
    TowerConfig,
    DecisionModel,
    certainty,
)


@pytest.fixture
def smoke_network() -> DecisionModel:
    torch.manual_seed(0)
    return DecisionModel(DEV_ARCH)


def test_check_smoke_forward_cpu(smoke_network: DecisionModel) -> None:
    batch_size, sequence_length, option_count = 2, 16, 3
    hidden_size = DEV_ARCH.width
    token_ids = torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length))
    option_vectors = torch.randn(batch_size, 1, option_count, hidden_size)
    option_mask = torch.ones(batch_size, 1, option_count, dtype=torch.bool)
    model_output = smoke_network(
        token_ids,
        binary_count=1,
        option_vectors=option_vectors,
        option_mask=option_mask,
        ordinal_count=1,
        level_counts=3,
        run_all_blocks=True,
    )
    assert model_output.noul is not None and model_output.noul.shape == (batch_size, 1)
    assert model_output.choice is not None and model_output.choice.shape == (batch_size, 1, option_count)
    assert torch.allclose(model_output.choice.sum(-1), torch.ones(batch_size, 1), atol=1e-5)
    assert model_output.score is not None and model_output.score.shape == (batch_size, 1, 3)
    assert model_output.lower_gate is not None
    assert model_output.blocks_executed == DEV_ARCH.depth


def test_check_confidence_uses_true_k_not_padded_width() -> None:
    """Compute certainty from the true option count k rather than the padded tensor width."""
    # A true k=2 point mass gives C=1; padding to width 4 with zeros must leave C unchanged.
    simplex = torch.tensor([[1.0, 0.0, 0.0, 0.0]])
    option_valid = torch.tensor([[True, True, False, False]])
    true_certainty = certainty(simplex, support_mask=option_valid)
    padded_certainty = certainty(simplex)  # would use k=4 incorrectly for a k=2 simplex
    assert float(true_certainty) == pytest.approx(1.0, abs=1e-5)
    # The padded-width formula also gives 1 for this point mass: (4*1 - 1)/(4-1).
    # Also check a near-uniform case over the true k:
    second_simplex = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
    assert float(certainty(second_simplex, support_mask=option_valid)) == pytest.approx(0.0, abs=1e-5)
    assert float(certainty(second_simplex, support_size=2)) == pytest.approx(0.0, abs=1e-5)
    # Using padded width k=4 instead of the true k=2 gives a nonzero result for uniform values.
    assert float(certainty(second_simplex)) != pytest.approx(0.0, abs=1e-3)


def test_check_early_exit_one_interior_blocks(smoke_network: DecisionModel) -> None:
    """An interior question prevents the entire request from exiting early."""
    batch_size, sequence_length, option_count = 1, 8, 4
    hidden_size = DEV_ARCH.width
    token_ids = torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length))

    # At tau=0, peak confidence always permits an exit after block 1.
    smoke_network.choice_tau = 0.0
    smoke_network.score_tau = 0.0
    early_output = smoke_network(
        token_ids,
        option_vectors=torch.randn(batch_size, 1, option_count, hidden_size),
        option_mask=torch.ones(batch_size, 1, option_count, dtype=torch.bool),
        allow_early_exit=True,
        run_all_blocks=False,
    )
    assert early_output.blocks_executed == 1
    assert early_output.exit_flags is not None and bool(early_output.exit_flags.all())

    # tau=1.01 is unreachable, so every question stays interior and the full stack runs.
    smoke_network.choice_tau = 1.01
    smoke_network.score_tau = 1.01
    full_output = smoke_network(
        token_ids,
        option_vectors=torch.randn(batch_size, 2, option_count, hidden_size),  # Two questions, both interior at this tau
        option_mask=torch.ones(batch_size, 2, option_count, dtype=torch.bool),
        allow_early_exit=True,
        run_all_blocks=False,
    )
    assert full_output.blocks_executed == DEV_ARCH.depth
    assert full_output.exit_flags is not None and not bool(full_output.exit_flags.any())

    # A sharp value paired with an interior value under mid τ must block the exit.
    # Check the gate directly using the model's early-exit semantics.
    smoke_network.choice_tau = 0.80
    smoke_network.score_tau = 0.80
    sharp_simplex = torch.tensor([[0.96, 0.02, 0.01, 0.01]])  # C ≈ 0.947
    interior_simplex = torch.tensor([[0.40, 0.30, 0.20, 0.10]])  # C ≈ 0.20
    from kane.model.confidence import certainty as certainty_fn

    certainty_values = torch.stack([certainty_fn(sharp_simplex), certainty_fn(interior_simplex)], dim=1)  # [1, 2]
    assert float(certainty_values[0, 0]) >= 0.80
    assert float(certainty_values[0, 1]) < 0.80
    gate_result = smoke_network._exit_gate(
        {"choice_confidence": certainty_values, "score_confidence": None},
        has_noul=False,
    )
    assert not bool(gate_result.item()), "one interior C must block early exit"

def test_check_refuse_context_longer_than_max(smoke_network: DecisionModel) -> None:
    # Shrink the context cap temporarily to keep the test fast.
    smoke_network.config.context_cap = 32
    token_ids = torch.randint(0, DEV_ARCH.vocab_entries, (1, 33))
    with pytest.raises(ContextOverflowError):
        smoke_network(token_ids, binary_count=1, run_all_blocks=True)


def test_check_option_permutation_equivariance(smoke_network: DecisionModel) -> None:
    torch.manual_seed(1)
    batch_size, sequence_length, option_count = 1, 8, 4
    hidden_size = DEV_ARCH.width
    token_ids = torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length))
    option_vectors = torch.randn(batch_size, 1, option_count, hidden_size)
    option_valid = torch.ones(batch_size, 1, option_count, dtype=torch.bool)

    model_output = smoke_network(
        token_ids, option_vectors=option_vectors, option_mask=option_valid, run_all_blocks=True
    )
    assert model_output.choice is not None
    simplex = model_output.choice[0, 0]

    permutation = torch.tensor([2, 0, 3, 1])
    permuted_options = option_vectors[:, :, permutation, :]
    permuted_output = smoke_network(
        token_ids, option_vectors=permuted_options, option_mask=option_valid, run_all_blocks=True
    )
    assert permuted_output.choice is not None
    permuted_simplex = permuted_output.choice[0, 0]
    # Permuting the options must apply the same permutation to the probabilities.
    assert torch.allclose(permuted_simplex, simplex[permutation], atol=1e-5, rtol=1e-4)


def test_check_full_text_config_is_object_only() -> None:
    """FULL_TEXT_ARCH describes an approximately 1B-parameter configuration; avoid constructing a model from it in tests."""
    assert FULL_TEXT_ARCH.context_cap == 32768
    assert FULL_TEXT_ARCH.window_span == 128
    estimate = FULL_TEXT_ARCH.parameter_estimate()
    # The rough estimate should stay within an order of magnitude of 1B (0.5B–2.5B).
    assert 500_000_000 <= estimate <= 2_500_000_000
    assert isinstance(DEV_ARCH, TowerConfig)
