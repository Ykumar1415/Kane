# Models

Kane separates a stable alias from the versioned checkpoint it resolves to. The package and the model release have different version numbers: this repository ships package `0.1.0`, while the first model design target is release `1.0.0`, currently unreleased.

See [architecture.md](architecture.md) for the network shared by these checkpoints and the [repository README](../README.md) for serving commands.

## Version and alias scheme

| Kind | Form | Example or meaning |
|------|------|--------------------|
| Package | Python package version | `0.1.0` |
| Model release | Semantic version | `1.0.0` |
| Versioned checkpoint id | `kane-<semver>-<modality>` | `kane-1.0.0-text`, `kane-1.0.0-vision` |
| Stable alias | Pointer to the current stable checkpoint | `kane-text`, `kane-vision` |

When weights exist, an alias resolves to a versioned id, and a response reports the versioned id that actually ran rather than the alias. Until then, both aliases are **specified and unresolved**.

The text and vision checkpoints of a release share the same text-tower weights. Vision adds a frozen vision encoder and a trained projection. A later semantic version may ship one modality without the other. Documentation is organized by architecture rather than duplicated per release.

## Catalog for design target 1.0.0

| Id or alias | Modality | Status and characteristics |
|-------------|----------|----------------------------|
| `kane-1.0.0-text` | Text | Design target. Multilingual encoder of about 1B parameters, no vision tower, 32,768-token context. Unreleased. |
| `kane-1.0.0-vision` | Text and images | Design target. The same text tower, plus a frozen vision encoder and projected patch vectors in the token stream. 32,768 tokens including image tokens. Unreleased. |
| `kane-text` | Text alias | Resolves to the current stable text checkpoint; unresolved until weights exist. |
| `kane-vision` | Text-plus-image alias | Resolves to the current stable vision checkpoint; unresolved until weights exist. |

There is no audio checkpoint.

### Text checkpoint

The text design target has:

- A multilingual encoder near 1B parameters.
- Windowed attention and a latent bank, as described in [architecture.md](architecture.md).
- An option-set head for noul, choice, and score.
- A 32,768-token context limit. Longer requests are refused.

### Vision checkpoint

The vision design target:

- Reuses the same text-tower weights as the text checkpoint of that release when both ship.
- Adds a frozen vision encoder.
- Trains a projection from patch vectors into the token stream.
- Lightly updates the option-set head on image decisions rather than retraining the text tower from scratch.
- Uses the same 32,768-token budget, with image tokens included.

## Routing

The router does not run a neural network. It applies this order:

1. If the caller supplies `model`, use that requested checkpoint or alias.
2. Otherwise, if `state` contains one or more images, select `kane-vision`.
3. Otherwise, select `kane-text`.

Image detection is a field check, not pixel inspection. A non-empty `images` field is sufficient; the router does not decode the image to decide where to send the request.

### Routing metadata

Every response includes a `routing` object with at least:

| Field | Meaning |
|-------|---------|
| `checkpoint` | The checkpoint id that ran |
| `reason` | `explicit`, `images`, or `text` |

The reasons mean:

- `explicit`: the caller supplied `model`.
- `images`: `model` was omitted and the state had an `images` field.
- `text`: `model` was omitted and the state had no images field.

The current server may add `requested`, `alias`, `design_id`, `alias_unresolved`, and `note` when it needs to explain alias resolution or the absence of released weights.

### Serving before weights exist

The server recognizes these local smoke-path ids:

- `kane-untrained-local-text`
- `kane-untrained-local-vision`

Aliases and design ids resolve to the matching local id while their weights are absent. Responses clearly identify that local checkpoint. The local path can use `kane.model.untrained`, a small random development network, to produce a valid noul/choice/score schema. It is not a trained model and its predictions must not be treated as release-quality output.

## Model catalog endpoint

`GET /v1/models` returns an object with a `models` array:

```json
{
  "models": [
    {
      "name": "kane-text",
      "description": "Alias for the multilingual text checkpoint.",
      "release_date": ""
    }
  ]
}
```

The live catalog also lists the vision alias, both versioned design ids, and both local untrained ids. Catalog entries use `name`, `description`, and `release_date`; optional metadata can include `aliases` and `status`.

## Loading checkpoints

Use the package-level loader for either a local directory or a Hub repository:

```python
from kane import load

text_checkpoint = load("/path/to/checkpoint-dir", modality="text")
vision_checkpoint = load("org/kane-1.0.0", modality="vision")
```

For a local source, the loader looks for `config.json` and `model.safetensors`. It accepts either a modality directory containing those files directly or a parent with a `<modality>/` child containing them. A Hub source downloads only the requested modality's subtree. Install Hub support with `uv sync --extra hub`.

The result exposes `.config` and `.state_dict`. When torch is available and the config can be mapped to `TowerConfig`, `.model` can contain a `DecisionModel` with the weights applied.

## Residency and cold loads

A cold checkpoint load costs seconds. The image field check costs microseconds. The server preloads the checkpoints it serves.

- If both checkpoints are resident, both remain available.
- If only one slot is available, the least-recently-used checkpoint is dropped.
- Routing does not inspect pixels to make this decision.

For calibration and release validation, continue with [training.md](training.md) and [data.md](data.md).
