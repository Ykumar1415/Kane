"""Train from a YAML in kane.train.configs.

``uv run kane-train --config <file>`` runs one full epoch on CUDA when an
NVIDIA GPU is available. The backbone tokenizer and frozen encoder are required.
The hash tokenizer is only for unit tests of the collate helper.
"""
from __future__ import annotations

import argparse
import json
import random

from kane.train.yaml_config import (
    resolve_profile,
    checkpoint_path,
    configs_dir,
    read_run_config,
)


def write_checkpoint(checkpoint_directory, step_index, network, model_settings, training_settings, run_config, loss_history, target_device, corpus_counts) -> None:
    import torch

    checkpoint_file = checkpoint_directory / f"step_{step_index:06d}.pt"
    torch.save(
        {
            "model_state": network.state_dict(),
            "config": {"model": model_settings, "training": training_settings, "data": run_config.get("data", {})},
            "step": step_index,
            "losses": loss_history,
            "device": str(target_device),
            "batch_corpora": corpus_counts,
        },
        checkpoint_file,
    )
    print(f"  wrote checkpoint {checkpoint_file}")


def run_batch(
    batch_examples, network, optimizer, text_encoder, vision_encoder, tower_config, max_sequence, target_device,
    early_probability, clip_norm, random_source, corpus_counts,
):
    import torch

    from kane.data.collate import build_batch, flatten_state
    from kane.train import run_train_step

    for training_example in batch_examples:
        if training_example.corpus:
            corpus_counts[training_example.corpus] = corpus_counts.get(training_example.corpus, 0) + 1
    batch = build_batch(
        batch_examples,
        width=tower_config.width,
        vocab_entries=tower_config.vocab_entries,
        max_tokens=max_sequence,
    )
    if text_encoder is not None:
        hidden_states, token_mask = text_encoder.encode_texts([flatten_state(training_example.state) for training_example in batch_examples], max_sequence)
        batch["inputs_embeds"] = hidden_states
        batch["attention_mask"] = token_mask
        batch["input_ids"] = torch.zeros(hidden_states.size(0), hidden_states.size(1), dtype=torch.long)
    if vision_encoder is not None:
        image_rows = []
        has_image = False
        for training_example in batch_examples:
            if training_example.images:
                image_rows.append(training_example.images[0])
                has_image = True
            else:
                image_rows.append(None)
        if has_image:
            batch["vision_patches"] = vision_encoder.encode_images(image_rows)
    return run_train_step(
        network,
        batch,
        optimizer,
        run_all_blocks=True,
        early_stop_probability=early_probability,
        device=target_device,
        random_source=random_source,
        clip_norm=clip_norm,
    )


def train_main() -> None:
    parser = argparse.ArgumentParser(description="Train Kane text checkpoint")
    parser.add_argument(
        "--config",
        type=str,
        default=str(configs_dir() / "kane-text-1.0.0.yaml"),
    )
    parser.add_argument("--steps", type=int, default=None, help="Override max_steps")
    parsed_args = parser.parse_args()

    run_config = read_run_config(parsed_args.config)
    seed = int(run_config.get("training", {}).get("seed", run_config.get("data", {}).get("seed", 0)))
    random.seed(seed)

    model_settings = resolve_profile(run_config)
    print("=" * 60)
    print("Kane training")
    print("=" * 60)
    print(f"config:  {parsed_args.config}")
    print(f"Select a YAML with:  uv run kane-train --config <path>")

    import torch

    from kane.data.collate import build_batch
    from kane.model import TowerConfig, DecisionModel
    from kane.train import select_device

    target_device = select_device(run_config.get("training", {}).get("device", "auto"))
    print(f"device:  {target_device}")
    print(f"model:   {run_config.get('model', {}).get('name')}  profile={run_config.get('model', {}).get('profile')}")
    print(f"backbone: {(run_config.get('model', {}).get('backbone') or {}).get('repo')} (load={ (run_config.get('model', {}).get('backbone') or {}).get('load') })")

    backbone_settings = run_config.get("model", {}).get("backbone") or {}
    if not backbone_settings.get("load"):
        raise SystemExit(
            "This config does not load a backbone. Training uses the backbone tokenizer "
            "and a frozen encoder. Set backbone.load: true. "
            "There is no hash-tokenizer training path."
        )

    backbone_settings = model_settings.get("backbone") or {}
    text_encoder = None
    if backbone_settings.get("load"):
        from kane.model.backbone import FrozenTextEncoder

        repo_id = str(backbone_settings.get("repo") or "")
        if not repo_id:
            raise SystemExit("backbone.load is true but backbone.repo is empty")
        print(f"loading frozen encoder {repo_id}")
        text_encoder = FrozenTextEncoder.from_pretrained(repo_id, target_device)
        model_settings["backbone_dim"] = text_encoder.hidden_size
        print(f"frozen encoder dim {text_encoder.hidden_size}; its weights are not trained")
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
        choice_tau=float(model_settings.get("tau_choice", 0.95)),
        score_tau=float(model_settings.get("tau_score", 0.95)),
        vision_width=model_settings.get("vision_proj_dim"),
        refine_steps=int(model_settings.get("n_refine", 2)),
        encoder_width=model_settings.get("backbone_dim"),
        name=str(model_settings.get("name", "kane-1.0.0-text")),
    )
    torch.manual_seed(seed)
    network = DecisionModel(tower_config).to(target_device)
    parameter_count = sum(p.numel() for p in network.parameters())
    print(f"parameters: {parameter_count:,}")

    training_settings = run_config.get("training", {})
    epoch_count = int(training_settings.get("epochs") or 1)
    step_limit = parsed_args.steps if parsed_args.steps is not None else training_settings.get("max_steps")
    max_steps = int(step_limit) if step_limit not in (None, "", "null") else None
    batch_size = int(training_settings.get("batch_size", 2))
    learning_rate = float(training_settings.get("lr", 1e-3))
    early_probability = float(training_settings.get("early_exit_train_prob", 0.25))
    checkpoint_interval = int(training_settings.get("checkpoint_every", 4))
    max_sequence = int(training_settings.get("max_seq_len", 128))

    vision_encoder = None
    vision_settings = run_config.get("model", {}).get("vision") or {}
    if model_settings.get("modality") == "vision":
        if not vision_settings.get("load", True):
            raise SystemExit("vision training requires model.vision.load: true")
        from kane.model.backbone import FrozenImageEncoder
        from kane.model.kane import PatchProjection

        vision_encoder = FrozenImageEncoder.from_pretrained(str(vision_settings["repo"]), target_device)
        print(f"frozen vision {vision_encoder.repo_id} dim {vision_encoder.hidden_size}")
        network.patch_projection = PatchProjection(vision_encoder.hidden_size, tower_config.width).to(target_device)
        network.config.vision_width = vision_encoder.hidden_size

    weight_decay = float(training_settings.get("weight_decay", 0.0))
    clip_norm = float(training_settings.get("gradient_clip", 1.0))
    optimizer = torch.optim.Adam(network.parameters(), lr=learning_rate, weight_decay=weight_decay)
    checkpoint_directory = checkpoint_path(run_config)
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

    # Snapshot one parameter to demonstrate that learning occurs.
    probe_parameter = next(network.parameters())
    with torch.no_grad():
        probe_before = probe_parameter.detach().float().abs().mean().item()

    random_source = random.Random(seed)
    loss_history: list[float] = []
    corpus_counts: dict[str, int] = {}

    print(f"\nTraining {epoch_count} epoch(s) on {target_device}" + (f", cap {max_steps} steps" if max_steps else " (full pass)"))
    from kane.data.mix import stream_training_examples

    step_index = 0
    calibration_rows: list = []
    calibration_capacity = int((run_config.get("data") or {}).get("calibration_size", 2048))
    for epoch_index in range(1, epoch_count + 1):
        buffer: list = []
        for training_example in stream_training_examples(run_config):
            if len(calibration_rows) < calibration_capacity and random_source.random() < float((run_config.get("data") or {}).get("calibration_fraction", 0.02)):
                calibration_rows.append(training_example)
                continue
            buffer.append(training_example)
            if len(buffer) < batch_size:
                continue
            step_index += 1
            step_metrics = run_batch(
                buffer, network, optimizer, text_encoder, vision_encoder, tower_config, max_sequence, target_device,
                early_probability, clip_norm, random_source, corpus_counts,
            )
            buffer = []
            loss_history.append(step_metrics["loss"])
            print(
                f"  epoch {epoch_index} step {step_index:06d}  loss={step_metrics['loss']:.6f}  "
                f"early={int(step_metrics.get('early', 0))}  blocks={int(step_metrics.get('blocks_run', 0))}"
            )
            if step_metrics["loss"] != step_metrics["loss"]:
                raise SystemExit("non-finite loss — aborting")
            if step_index % checkpoint_interval == 0:
                write_checkpoint(checkpoint_directory, step_index, network, model_settings, training_settings, run_config, loss_history, target_device, corpus_counts)
            if max_steps is not None and step_index >= max_steps:
                break
        if max_steps is not None and step_index >= max_steps:
            break
    if step_index == 0:
        raise SystemExit("No training rows. Check corpus ids and network access.")
    write_checkpoint(checkpoint_directory, step_index, network, model_settings, training_settings, run_config, loss_history, target_device, corpus_counts)

    with torch.no_grad():
        probe_after = probe_parameter.detach().float().abs().mean().item()
    print(f"\nparam mean-abs before={probe_before:.8f} after={probe_after:.8f}  Δ={probe_after - probe_before:.8e}")
    print("Corpora seen in train batches:")
    for cid, n in sorted(corpus_counts.items(), key=lambda x: -x[1]):
        print(f"  {cid}: {n}")

    fitted_temperatures: dict[str, float] = {}
    calibration_rows = calibration_rows
    if calibration_rows:
        from kane.train.calibration import fit_primitive_temperatures

        calibration_batch = build_batch(
            calibration_rows[:32],
            width=tower_config.width,
            vocab_entries=tower_config.vocab_entries,
            max_tokens=max_sequence,
        )
        calibration_batch = {
            k: (v.to(target_device) if isinstance(v, torch.Tensor) else v)
            for k, v in calibration_batch.items()
        }
        network.eval()
        with torch.no_grad():
            calibration_output = network(
                calibration_batch["input_ids"],
                token_mask=calibration_batch.get("attention_mask"),
                binary_count=calibration_batch.get("noul_count"),
                option_vectors=calibration_batch.get("choice_options"),
                option_mask=calibration_batch.get("choice_mask"),
                ordinal_count=calibration_batch.get("score_count"),
                level_counts=calibration_batch.get("score_n_levels"),
                run_all_blocks=True,
            )
        calibration_groups = {}
        if calibration_output.noul is not None and "noul_target" in calibration_batch:
            calibration_groups["noul"] = (calibration_output.noul.detach().cpu(), calibration_batch["noul_target"].detach().cpu())
        if calibration_output.choice is not None and "choice_target" in calibration_batch:
            calibration_groups["choice"] = (
                calibration_output.choice.detach().cpu(),
                calibration_batch["choice_target"].detach().cpu(),
            )
        if calibration_groups:
            fitted_temperatures = fit_primitive_temperatures(calibration_groups)
            from kane.train.calibration import fit_cardinality_parameters

            fitted_cardinality = fit_cardinality_parameters(network, calibration_batch, step_count=20)
            (checkpoint_directory / "temperature.json").write_text(
                json.dumps(
                    {
                        "scalar_temperature": fitted_temperatures,
                        "cardinality": fitted_cardinality,
                        "split": "calibration",
                    },
                    indent=2,
                ),
                encoding="utf-8",
            )
            print(f"calibration temperatures: {fitted_temperatures} cardinality={fitted_cardinality}")

    metadata_path = checkpoint_directory / "last_run.json"
    metadata_path.write_text(
        json.dumps(
            {
                "losses": loss_history,
                "checkpoint_dir": str(checkpoint_directory),
                "device": str(target_device),
                "yielded": corpus_counts,
                "batch_corpora": corpus_counts,
                "param_delta": probe_after - probe_before,
                "scalar_temperature": fitted_temperatures,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"run metadata → {metadata_path}")
    print("done.")


if __name__ == "__main__":
    train_main()
