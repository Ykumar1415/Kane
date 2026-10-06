# Kane documentation

Kane turns one state and a map of typed questions into probabilities in one forward pass. The caller chooses the question ids; Kane returns those ids with the answers but does not encode them as model inputs. It does not generate text.

A sharp simplex is a steady signal. An interior simplex is a wobble. For choice and score answers, `confidence` reports that distinction as \(C(q)\); noul answers carry only \(P(\\mathrm{yes})\).

## Current status

| Item | Status |
|------|--------|
| Package | `kane` version `0.1.0` |
| Design checkpoints | `kane-1.0.0-text` and `kane-1.0.0-vision`, both unreleased |
| Stable aliases | `kane-text` and `kane-vision`; specified but unresolved until weights exist |
| Published weights | Not yet available |
| Implemented in this tree | Losses, text trainer, evaluation, local server, client, and data pipeline |

Until a checkpoint is loaded, the local server can answer through `kane.model.untrained`, a small randomly initialized development network. Its responses exercise the real schema; they are not trained-model predictions. A deterministic schema-valid fallback is also available when the torch path cannot run.

The run configurations live in `src/kane/train/configs/`. The main commands are `uv run kane-train`, `uv run kane-eval`, and `uv run kane-serve`. The [repository README](../README.md) contains installation, request/response examples, Docker commands, and the license.

## Documentation map

| Document | What it covers |
|----------|----------------|
| [architecture.md](architecture.md) | Request and answer contract, confidence, windowed encoder, latent bank, option-set head, score model, cardinality temperature, early exit, languages, and worked examples |
| [models.md](models.md) | Version scheme, checkpoint catalog, aliases, routing fields, model loading, and checkpoint residency |
| [training.md](training.md) | Proper-scoring objectives, isotonic residual, calibration, optimization order, run configs, and release checks |
| [data.md](data.md) | Label policy, allowed transforms, split construction, text corpora, held-out sets, and vision data |

## Implementation landmarks

| Area | Current names |
|------|---------------|
| HTTP client | `kane.client.KaneClient`; `KaneClient.decide(request_state=..., question_map=..., requested_model=...)` |
| Checkpoint loading | `from kane import load`; `load(source, modality="text")` or `modality="vision"` |
| Network | `kane.model.kane.DecisionModel`, configured by `kane.model.config.TowerConfig` |
| Local no-weight path | `kane.model.untrained` |
| Training step | `kane.train.step.run_train_step` |
| Batch construction | `kane.data.collate.build_batch` |
| Split construction | `kane.data.splits.carve_partitions` |
| Confidence | `certainty` in `kane.model.confidence` for tensors and `kane.eval.metrics` for scalar values |

These names describe the code in this repository. Checkpoint ids and the JSON wire keys remain stable independently of these Python names.
