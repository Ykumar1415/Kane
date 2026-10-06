# Kane

Kane is a system-one decision model. Give it one state and a map of typed questions; one forward pass returns a probability for every permitted answer. It does not generate text.

A steady signal produces a concentrated probability simplex; an unsteady one leaves it interior. The confidence readout \(C(q)\) reports the difference.

The two checkpoint families are `kane-text` for text and `kane-vision` for text plus images. Both use the same multilingual text tower, so language does not select a route. The design context limit is 32,768 tokens; longer requests are refused rather than cropped.

The HTTP surface is TypeSafe-compatible:

- `POST /v1/systemone` returns decisions.
- `GET /v1/models` returns the model catalog.

## Decision primitives

### Noul

A noul is a yes/no question. Its answer is \(P(\\mathrm{yes})\), represented by `noul` in \([0,1]\). It has no `confidence` field.

```json
{ "type": "noul", "noul": 0.91 }
```

### Choice

A choice has between 2 and 255 named options. `choice` is the option with greatest probability. `probabilities` is a simplex over all option names, and `confidence` is \(C(q)\).

```json
{
  "type": "choice",
  "choice": "billing",
  "probabilities": {"billing": 0.96, "technical": 0.02, "sales": 0.01, "other": 0.01},
  "confidence": 0.947
}
```

### Score

A score uses an ordered rubric with 2 to 10 levels, lowest first. The returned `score` is the expectation \(\sum_i i\,q(i)\). `legend` preserves the caller's rubric order.

```json
{
  "type": "score",
  "score": 1.93,
  "legend": ["not urgent", "soon", "blocking"],
  "probabilities": {"0": 0.02, "1": 0.03, "2": 0.95},
  "confidence": 0.925
}
```

Question ids belong to the caller. They come back as keys in `answers`; they are not model inputs.

## Request and response example

Request:

```json
{
  "model": "kane-text",
  "state": {
    "subject": "Duplicate charge on invoice #4411",
    "body": "We were billed twice for March. Refund the duplicate today or we cancel."
  },
  "questions": {
    "department": {
      "type": "choice",
      "instructions": "Which team should handle this?",
      "criteria": {
        "billing": "invoices, payments, refunds",
        "technical": "bugs and outages",
        "sales": "pricing and contracts",
        "other": "everything else"
      }
    },
    "urgency": {
      "type": "score",
      "instructions": "How urgent is this?",
      "criteria": ["not urgent", "soon", "blocking"]
    },
    "refund": {
      "type": "noul",
      "instructions": "Does the user explicitly request a refund?"
    }
  }
}
```

Response shape, using the local untrained checkpoint that serves requests before released weights are available:

```json
{
  "model": "kane-untrained-local-text",
  "answers": {
    "department": {
      "type": "choice",
      "choice": "billing",
      "probabilities": {"billing": 0.96, "technical": 0.02, "sales": 0.01, "other": 0.01},
      "confidence": 0.947
    },
    "urgency": {
      "type": "score",
      "score": 1.93,
      "legend": ["not urgent", "soon", "blocking"],
      "probabilities": {"0": 0.02, "1": 0.03, "2": 0.95},
      "confidence": 0.925
    },
    "refund": {"type": "noul", "noul": 0.97}
  },
  "usage": {"input_tokens": 40, "output_tokens": 0},
  "routing": {
    "checkpoint": "kane-untrained-local-text",
    "reason": "text"
  }
}
```

To route a text-and-image state to the vision checkpoint, put an `images` array containing image bytes on `state` and omit `model`. An explicit `model` overrides image detection.

### Starter question maps

These factories return editable question maps. Each call creates a fresh dictionary:

- `kane.presets.support_triage_questions`
- `kane.presets.safety_guard_questions`
- `kane.presets.content_moderation_questions`

For example:

```python
import kane.presets

questions = kane.presets.support_triage_questions()
```

## Install

For the local server:

```bash
uv sync --extra serve
```

For training and evaluation, include the train and development extras as well:

```bash
uv sync --extra train --extra dev --extra serve
```

The core package does not require torch. On Windows, run `uv sync` in PowerShell from this directory. A plain virtual environment can use:

```bash
pip install -e ".[serve]"
```

## Serve and call Kane

Start a local server without an API key:

```bash
uv run kane-serve --host 127.0.0.1 --port 8000
```

Call it with curl:

```bash
curl -s http://127.0.0.1:8000/v1/systemone \
  -H 'Content-Type: application/json' \
  -d '{"model":"kane-text","state":"Refund the duplicate charge.","questions":{"refund":{"type":"noul","instructions":"Does the user request a refund?"}}}'
```

Or use the current Python client:

```python
from kane.client import KaneClient

client = KaneClient("http://127.0.0.1:8000")
result = client.decide(
    request_state="Refund the duplicate charge today or we cancel.",
    question_map={
        "refund": {
            "type": "noul",
            "instructions": "Does the user request a refund?",
        },
    },
    requested_model="kane-text",
)
print(result["answers"]["refund"]["noul"])
```

`client.list_models()` reads `GET /v1/models` and returns the catalog's inner `models` list.

The TypeScript SDK, `@kane/sdk`, is in [`sdk/typescript/`](sdk/typescript/). It also needs no API key. Images are carried in the request's `state` field.

To point a TypeSafe client at this server, set:

```bash
export TYPESAFE_BASE_URL=http://127.0.0.1:8000
export TYPESAFE_API_KEY=local
```

Use `kane-text` or `kane-vision` as `model`. The TypeSafe SDK requires a non-empty `TYPESAFE_API_KEY` before it will send; the Kane server ignores that header.

### Docker

The default Compose configuration runs on CPU:

```bash
docker compose up --build
```

For the GPU override:

```bash
docker compose -f compose.yaml -f compose.cuda.yaml up --build
```

The image does not download weights.

## Train, evaluate, and load checkpoints

The shared and release-run configurations are:

- `src/kane/train/configs/base.yaml`
- `src/kane/train/configs/kane-text-1.0.0.yaml`
- `src/kane/train/configs/kane-vision-1.0.0.yaml`

Checkpoints are written under `src/kane/train/checkpoints/`.

The text and vision release configs describe full runs: one epoch, no row cap, CUDA, and the frozen `jhu-clsp/mmBERT-base` encoder and tokenizer. The vision config additionally loads frozen SigLIP2 and retains the text corpora so the head does not forget text questions. The hash tokenizer is only a smoke-test path, not a training path.

```bash
uv sync --extra train
uv run kane-train --config src/kane/train/configs/kane-text-1.0.0.yaml
uv run kane-train --config src/kane/train/configs/kane-vision-1.0.0.yaml
```

The text loader streams rows from each corpus and supports a per-corpus cap through `max_examples_per_corpus`; the supplied full-run config sets it to `null`, meaning no cap. Calibration rows are diverted out of training. After the optimization steps, a scalar temperature per primitive is written beside the checkpoint, with cardinality-temperature values recorded in `temperature.json`. Training uses proper scoring, including log loss and Brier terms on the simplex. See [docs/training.md](docs/training.md).

Load a local checkpoint directory or a Hugging Face Hub repository with the same entry point:

```python
from kane import load

checkpoint = load("/path/to/checkpoint-dir", modality="text")
```

A local directory must contain `config.json` and `model.safetensors`. A Hub id downloads only the requested modality's subtree; install the Hub extra first:

```bash
uv sync --extra hub
```

## Documentation

- [Documentation index](docs/README.md)
- [Architecture](docs/architecture.md): request contract, primitives, confidence, network, windows, score head, and early exit.
- [Models](docs/models.md): checkpoint ids, aliases, routing, and loading.
- [Training](docs/training.md): objectives, optimization order, calibration, and release checks.
- [Data](docs/data.md): corpora, transforms, holdouts, and splits.

## Citation

Kane is a renamed derivative of Vane. If you use it in research, cite the original project:

```bibtex
@software{vane2026,
  title   = {Vane: An Open-Source System One Decision Model},
  year    = {2026},
  author  = {ajaman190},
  url     = {https://github.com/ajaman190/vane},
  license = {Apache-2.0}
}
```

## License

Kane is released under the [Apache License 2.0](LICENSE).
