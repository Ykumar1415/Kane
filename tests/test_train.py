"""Smoke tests for training and losses that skip cleanly when torch is unavailable.

Requires torch, the same optional extra used by kane.model and kane.train.
"""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from kane.model import DEV_ARCH, DecisionModel  # noqa: E402
from kane.train import (  # noqa: E402
    simplex_objective,
    isotonic_penalty,
    binary_objective,
    run_train_step,
    ordinal_objective,
)
from kane.train.calibration import (  # noqa: E402
    fit_primitive_temperatures,
    fit_exit_thresholds,
)


def test_check_losses_finite_on_simplex() -> None:
    binary_prediction = torch.tensor([0.7])
    binary_target = torch.tensor([0.6])
    binary_loss_value = binary_objective(binary_prediction, binary_target)
    assert torch.isfinite(binary_loss_value)

    choice_prediction = torch.tensor([[0.5, 0.3, 0.2]])
    option_target = torch.tensor([[0.4, 0.4, 0.2]])
    simplex_loss_value = simplex_objective(choice_prediction, option_target)
    assert torch.isfinite(simplex_loss_value)

    score_prediction = torch.tensor([[0.1, 0.2, 0.7]])
    ordinal_target = torch.tensor([[0.05, 0.15, 0.8]])  # Target distribution is unimodal.
    gate_value = torch.tensor([0.6])
    ordinal_loss_value = ordinal_objective(score_prediction, ordinal_target, lower_gate=gate_value)
    assert torch.isfinite(ordinal_loss_value)


def test_check_isotonic_penalty_non_negative() -> None:
    torch.manual_seed(0)
    # Deliberately miscalibrate predictions: high q for low y and vice versa.
    predictions = torch.linspace(0.1, 0.9, 32)
    outcomes = 1.0 - predictions + 0.05 * torch.randn(32)
    outcomes = outcomes.clamp(0, 1)
    residual = isotonic_penalty(predictions, outcomes, min_batch_size=64, allow_small_batch=True)
    assert float(residual) >= -1e-7
    assert torch.isfinite(residual)


def test_check_run_train_step_runs_without_nan() -> None:
    torch.manual_seed(0)
    network = DecisionModel(DEV_ARCH)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    batch_size, sequence_length, option_count = 2, 16, 3
    hidden_size = DEV_ARCH.width
    batch = {
        "input_ids": torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length)),
        "noul_count": 1,
        "noul_target": torch.tensor([[0.8], [0.2]]),
        "choice_options": torch.randn(batch_size, 1, option_count, hidden_size),
        "choice_mask": torch.ones(batch_size, 1, option_count, dtype=torch.bool),
        "choice_target": torch.tensor([[[0.7, 0.2, 0.1]], [[0.1, 0.1, 0.8]]]),
        "score_count": 1,
        "score_n_levels": 3,
        "score_target": torch.tensor(
            [[[0.1, 0.2, 0.7]], [[0.6, 0.3, 0.1]]],
        ),
    }
    # Measure the loss before the update.
    with torch.no_grad():
        initial_output = network(
            batch["input_ids"],
            binary_count=1,
            option_vectors=batch["choice_options"],
            option_mask=batch["choice_mask"],
            ordinal_count=1,
            level_counts=3,
            run_all_blocks=True,
        )
        initial_loss = (
            binary_objective(initial_output.noul, batch["noul_target"])
            + simplex_objective(initial_output.choice.reshape(-1, option_count), batch["choice_target"].reshape(-1, option_count))
            + ordinal_objective(
                initial_output.score.reshape(-1, 3),
                batch["score_target"].reshape(-1, 3),
                lower_gate=initial_output.lower_gate.reshape(-1),
            )
        )

    step_metrics = run_train_step(network, batch, optimizer, run_all_blocks=True)
    assert "loss" in step_metrics
    assert step_metrics["loss"] == step_metrics["loss"]  # Loss must not be NaN.

    with torch.no_grad():
        updated_output = network(
            batch["input_ids"],
            binary_count=1,
            option_vectors=batch["choice_options"],
            option_mask=batch["choice_mask"],
            ordinal_count=1,
            level_counts=3,
            run_all_blocks=True,
        )
        updated_loss = (
            binary_objective(updated_output.noul, batch["noul_target"])
            + simplex_objective(updated_output.choice.reshape(-1, option_count), batch["choice_target"].reshape(-1, option_count))
            + ordinal_objective(
                updated_output.score.reshape(-1, 3),
                batch["score_target"].reshape(-1, 3),
                lower_gate=updated_output.lower_gate.reshape(-1),
            )
        )
    # Prefer a decrease, but allow a flat result on a tiny random network.
    assert torch.isfinite(initial_loss) and torch.isfinite(updated_loss)
    assert float(updated_loss) <= float(initial_loss) + 0.5  # Soft guard against the loss blowing up.


def test_check_cardinality_parameters_fit_on_a_batch() -> None:
    from kane.train.calibration import fit_cardinality_parameters

    torch.manual_seed(0)
    network = DecisionModel(DEV_ARCH)
    batch_size, sequence_length, hidden_size = 2, 16, DEV_ARCH.width
    batch = {
        "input_ids": torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length)),
        "attention_mask": torch.ones(batch_size, sequence_length, dtype=torch.bool),
        "noul_count": 1,
        "noul_target": torch.tensor([[1.0], [0.0]]),
        "choice_options": torch.randn(batch_size, 1, 3, hidden_size),
        "choice_mask": torch.ones(batch_size, 1, 3, dtype=torch.bool),
        "choice_target": torch.tensor([[[1.0, 0.0, 0.0]], [[0.0, 1.0, 0.0]]]),
    }
    before = float(network.decision_heads.choice_temp_b.detach())
    fitted = fit_cardinality_parameters(network, batch, step_count=3, learning_rate=0.1)
    assert set(fitted) == {"a_choice", "b_choice", "a_score", "b_score"}
    assert all(v == v for v in fitted.values())
    assert float(network.decision_heads.choice_temp_b.detach()) != before or fitted["b_choice"] == before


def test_check_two_pole_pair_mixes_both_ends() -> None:
    from kane.data.mix import blend_opposite_poles
    from kane.data.schema import TrainingExample, Question, QuestionKind, Partition

    low_example = TrainingExample(
        state="thanks, no rush",
        questions={
            "s": Question(
                type=QuestionKind.SCORE,
                target=(0.9, 0.1, 0.0),
                levels=("calm", "mixed", "furious"),
            )
        },
        split=Partition.TRAIN,
        corpus="x",
    )
    high_example = TrainingExample(
        state="this blocks payroll",
        questions={
            "s": Question(
                type=QuestionKind.SCORE,
                target=(0.0, 0.1, 0.9),
                levels=("calm", "mixed", "furious"),
            )
        },
        split=Partition.TRAIN,
        corpus="x",
    )
    pairs = blend_opposite_poles([low_example, high_example], pair_count=4, seed=0)
    assert pairs
    target = pairs[0].questions["two_pole"].target
    assert target[0] > 0.2 and target[2] > 0.2
    level_masses = torch.tensor([[0.9, 0.1], [0.2, 0.8]])
    target = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    temperature = fit_primitive_temperatures({"choice": (level_masses, target)})
    assert set(temperature) == {"choice"}
    assert temperature["choice"] in {0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0}
    with pytest.raises(NotImplementedError, match="calibration"):
        fit_exit_thresholds()


def test_check_corn_alpha_weights_lower_pole() -> None:
    """The lower CORN component is scaled by α, while μ2 = μ1 + softplus(δ) sits above μ1."""
    from kane.model.heads import OrdinalHead

    torch.manual_seed(0)
    head = OrdinalHead(width=8, head_count=2, level_cap=5)
    # Drive the gate to α≈1 so component 1 receives all mass, and create a clear μ gap.
    with torch.no_grad():
        head.gate.weight.zero_()
        head.gate.bias.fill_(10.0)  # Sigmoid drives α close to 1.
        head.mu.weight.zero_()
        head.mu.bias.fill_(-2.0)  # Keep μ1 low.
        head.delta.weight.zero_()
        head.delta.bias.fill_(4.0)  # Large softplus makes μ2 much greater than μ1.
        head.corn_offsets.zero_()
        head.corn_slopes.weight.zero_()
        head.corn_slopes.bias.zero_()

    query = torch.zeros(1, 8)
    bank_states = torch.zeros(1, 2, 8)
    level_masses, gate_value = head(query, bank_states, level_count=5, temp_scale=1.0)
    assert float(gate_value.item()) > 0.99
    # With α≈1, the output approximates P(μ1). Under the add-μ convention, larger μ raises levels,
    # so the lower μ1 must place more mass on lower indices than μ2.
    # The expectation with α≈1 should therefore be below the one with α≈0.
    with torch.no_grad():
        head.gate.bias.fill_(-10.0)  # α near 0 selects the higher component.
    upper_masses, upper_gate = head(query, bank_states, level_count=5, temp_scale=1.0)
    assert float(upper_gate.item()) < 0.01
    level_indices = torch.arange(5, dtype=level_masses.dtype)
    lower_expectation = (level_masses.squeeze(0) * level_indices).sum().detach()
    upper_expectation = (upper_masses.squeeze(0) * level_indices).sum().detach()
    assert float(lower_expectation) < float(upper_expectation), (
        f"α on lower pole expected E_low < E_high; got {float(lower_expectation)} vs {float(upper_expectation)}"
    )


def test_check_early_exit_train_path_can_be_forced() -> None:
    """Setting stop_after_first=True halts training after block 1 without consulting the serving τ thresholds."""
    torch.manual_seed(0)
    network = DecisionModel(DEV_ARCH)
    optimizer = torch.optim.Adam(network.parameters(), lr=1e-3)
    batch_size, sequence_length, option_count = 2, 16, 3
    hidden_size = DEV_ARCH.width
    batch = {
        "input_ids": torch.randint(0, DEV_ARCH.vocab_entries, (batch_size, sequence_length)),
        "noul_count": 1,
        "noul_target": torch.tensor([[0.8], [0.2]]),
        "choice_options": torch.randn(batch_size, 1, option_count, hidden_size),
        "choice_mask": torch.ones(batch_size, 1, option_count, dtype=torch.bool),
        "choice_target": torch.tensor([[[0.7, 0.2, 0.1]], [[0.1, 0.1, 0.8]]]),
    }
    # Serving would never exit at this impossible τ, but the training stop must still take effect.
    network.choice_tau = 1.01
    network.score_tau = 1.01
    step_metrics = run_train_step(
        network, batch, optimizer, stop_after_first=True, run_all_blocks=False, device="cpu"
    )
    assert step_metrics["early"] == 1.0
    assert step_metrics["blocks_run"] == 1.0
    assert step_metrics["loss"] == step_metrics["loss"]
