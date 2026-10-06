"""Evaluate a text checkpoint on the carved-out development slice."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from kane.train.yaml_config import resolve_profile, configs_dir, read_run_config


def evaluate_main() -> None:
    parser = argparse.ArgumentParser(description="Eval Kane text checkpoint")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--config",
        type=str,
        default=str(configs_dir() / "kane-text-1.0.0.yaml"),
    )
    parser.add_argument("--max-examples", type=int, default=32)
    parsed_args = parser.parse_args()

    import torch

    from kane.data.collate import build_batch
    from kane.data.mix import build_corpus_mix
    from kane.eval.metrics import batch_metrics
    from kane.model import TowerConfig, DecisionModel
    from kane.train import select_device
    from kane.train.losses import simplex_objective, binary_objective, ordinal_objective

    run_config = read_run_config(parsed_args.config)
    target_device = select_device(run_config.get("training", {}).get("device", "auto"))

    checkpoint_data = torch.load(parsed_args.checkpoint, map_location="cpu", weights_only=False)
    model_settings = checkpoint_data.get("config", {}).get("model") or resolve_profile(run_config)
    tower_config = TowerConfig(
        width=int(model_settings.get("d_model", 64)),
        depth=int(model_settings.get("n_blocks", 2)),
        head_count=int(model_settings.get("n_heads", 4)),
        ff_width=int(model_settings.get("d_ff", 128)),
        window_span=int(model_settings.get("window_size", 128)),
        context_cap=int(model_settings.get("max_context", 32768)),
        vocab_entries=int(model_settings.get("vocab_size", 256)),
        level_cap=int(model_settings.get("max_levels", 5)),
        drop_rate=float(model_settings.get("dropout", 0.0)),
        name=str(model_settings.get("name", "kane-1.0.0-text")),
    )
    network = DecisionModel(tower_config)
    network.load_state_dict(checkpoint_data["model_state"], strict=False)
    network.to(target_device)
    network.eval()

    # Prefer the carved development split for held-out rows; otherwise reuse the mix.
    corpus_mix = build_corpus_mix(run_config)
    held_out_rows = []
    if corpus_mix.splits is not None and corpus_mix.splits.development:
        held_out_rows = list(corpus_mix.splits.development)
    elif corpus_mix.examples:
        held_out_rows = list(corpus_mix.examples)
    held_out_rows = held_out_rows[: parsed_args.max_examples]
    if not held_out_rows:
        raise SystemExit("no held-out examples available for eval")

    print(f"Evaluating {len(held_out_rows)} examples on {target_device}")
    print(f"checkpoint: {parsed_args.checkpoint}")

    batch = build_batch(
        held_out_rows,
        width=tower_config.width,
        vocab_entries=tower_config.vocab_entries,
        max_tokens=int(run_config.get("training", {}).get("max_seq_len", 128)),
    )
    batch = {
        batch_key: (
            batch_value.to(target_device)
            if isinstance(batch_value, torch.Tensor)
            else batch_value
        )
        for batch_key, batch_value in batch.items()
    }

    with torch.no_grad():
        model_output = network(
            batch["input_ids"],
            token_mask=batch.get("attention_mask"),
            binary_count=batch.get("noul_count"),
            option_vectors=batch.get("choice_options"),
            option_mask=batch.get("choice_mask"),
            ordinal_count=batch.get("score_count"),
            level_counts=batch.get("score_n_levels"),
            run_all_blocks=True,
        )

    loss_total = 0.0
    term_count = 0
    metric_map: dict[str, float] = {}

    if model_output.noul is not None and "noul_target" in batch:
        binary_loss_value = binary_objective(model_output.noul, batch["noul_target"])
        loss_total += float(binary_loss_value)
        term_count += 1
        predictions = model_output.noul.detach().cpu().reshape(-1).tolist()
        targets = batch["noul_target"].detach().cpu().reshape(-1).tolist()
        metric_values = batch_metrics(predictions, targets)
        metric_map["noul_brier"] = metric_values["brier"]
        metric_map["noul_logloss"] = metric_values["logloss"]
        # Binary accuracy with a 0.5 threshold
        accuracy = sum(
            1 for p, t in zip(predictions, targets) if (p >= 0.5) == (t >= 0.5)
        ) / max(1, len(predictions))
        metric_map["noul_accuracy"] = accuracy

    if model_output.choice is not None and "choice_target" in batch:
        predicted = model_output.choice
        target = batch["choice_target"]
        option_valid = batch.get("choice_mask")
        batch_size, choice_count, option_count = predicted.shape
        correct_count = 0
        row_total = 0
        brier_total = 0.0
        for batch_index in range(batch_size):
            for question_index in range(choice_count):
                if option_valid is not None:
                    option_mask_row = option_valid[batch_index, question_index]
                    true_option_count = int(option_mask_row.sum().item())
                    if true_option_count < 2:
                        continue
                    simplex = predicted[batch_index, question_index, :true_option_count]
                    target_simplex = target[
                        batch_index, question_index, :true_option_count
                    ]
                else:
                    simplex = predicted[batch_index, question_index]
                    target_simplex = target[batch_index, question_index]
                predicted_index = int(simplex.argmax().item())
                true_index = int(target_simplex.argmax().item())
                correct_count += int(predicted_index == true_index)
                row_total += 1
                brier_total += float(((simplex - target_simplex) ** 2).sum().item())
        simplex_loss_value = simplex_objective(predicted.reshape(-1, option_count), target.reshape(-1, option_count))
        loss_total += float(simplex_loss_value)
        term_count += 1
        metric_map["choice_accuracy"] = correct_count / max(1, row_total)
        metric_map["choice_brier"] = brier_total / max(1, row_total)

    if model_output.score is not None and "score_target" in batch:
        predicted = model_output.score
        target = batch["score_target"]
        ordinal_loss_value = ordinal_objective(predicted.reshape(-1, predicted.size(-1)), target.reshape(-1, target.size(-1)), lower_gate=model_output.lower_gate.reshape(-1) if model_output.lower_gate is not None else None)
        loss_total += float(ordinal_loss_value)
        term_count += 1
        metric_map["score_brier"] = float(
            ((predicted - target) ** 2).sum(dim=-1).mean().item()
        )

    metric_map["loss"] = loss_total / max(1, term_count)
    print("\nMetrics:")
    for metric_name, metric_value in metric_map.items():
        assert metric_value == metric_value, f"non-finite metric {metric_name}"
        print(f"  {metric_name}: {metric_value:.6f}")

    output_path = Path(parsed_args.checkpoint).with_suffix(".eval.json")
    output_path.write_text(json.dumps(metric_map, indent=2), encoding="utf-8")
    print(f"wrote {output_path}")


if __name__ == "__main__":
    evaluate_main()
