# Data

Kane trains on human-labeled public data. Targets are distributions, not synthetic teacher outputs. This page defines the label policy, permitted transforms, split order, corpus mix, and held-out sets. See [training.md](training.md) for how those targets enter the losses.

## Label policy

When several annotators label an item, the soft target \(\pi\) is their vote share. Use a one-hot target only for a certain fact or a single agreed label.

The policy has three prohibitions:

- No model-written questions.
- No model-written labels.
- No target corpus whose labels were written by a generative model.

A second model's probability distribution is not a target either. Human labels can be transformed, but a transform must not create a new target.

## Allowed transforms

Only these transforms of a human item are allowed:

- Paraphrase.
- Shuffle option order.
- Flip the state between raw text and nested JSON.
- Inject a random distractor question.

The original human supervision remains the target after any of these transforms.

## Split construction and order

Every set is divided into **train**, **development**, **calibration**, and **test** before any checkpoint is selected.

| Split | Purpose |
|-------|---------|
| `train` | Fit the option-set head and score components, and fit the encoder if it is unfrozen |
| `development` | Choose hyperparameters and monitor fitting |
| `calibration` | Fit \(T(\mathrm{type},k)\), reserve fitting for \(\tau(\mathrm{type},k)\), and verify that a monotone map no longer reduces Brier |
| `test` | Open once for the final evaluation |

\(T(\mathrm{type},k)\) and \(\tau(\mathrm{type},k)\) belong to calibration only. The isotonic gap is a training-batch term; whether the head is finished is read on calibration. The test split is opened once.

The implementation helper `kane.data.splits.carve_partitions` performs the split with a fixed seed. It shuffles a copy, removes disjoint development and calibration slices, and leaves the remaining rows in train. It does not make development and calibration aliases of the same full validation set, and it refuses rows already marked as test. BANKING77 has no validation split, so its development and calibration slices come from its training data only.

## Text training corpora

| Corpus or probe | Role | Primitive |
|-----------------|------|-----------|
| `AmazonScience/massive` | 51 languages, 60 intents | choice |
| `clinc_oos` | CLINC-150 in-scope and out-of-scope examples | choice |
| `Tobi-Bueck/customer-support-tickets` | Queue labels | choice |
| `PolyAI/banking77` | 13,083 queries, 77 intents; **TRAIN split only** for fitting | choice, high \(k\) |
| `google/boolq` | Yes/no questions | noul |
| `nyu-mll/multi_nli` | Natural-language inference | choice |
| `xnli` | Cross-lingual natural-language inference | choice |
| `facebook/anli` rounds 1-3 | Adversarial natural-language inference | choice |
| `fever` | Supported, refuted, or not-enough-info | choice |
| `google-research-datasets/go_emotions` | 28 emotions with multiple annotators | choice, soft \(\pi\) |
| `google/civil_comments` | Toxicity | noul and score |
| `deepset/prompt-injections` | Prompt-injection detection | noul |
| `lmsys/toxic-chat` | Toxicity | noul |
| `zefang-liu/phishing-email-dataset` | Phishing detection | noul |
| `SetFit/enron_spam` | Spam detection | noul |
| `nvidia/HelpSteer2` | Five axes scored 0-4 | score |
| `SetFit/sst5` | **TRAIN split only** | score |
| `microsoft/ms_marco` | Binary passage relevance | noul |
| `pfb30/multi_woz_2_2` | Verified goal success at dialogue end is the label; prefixes are states | noul and score |
| Compiled knowledge quiz | Short public facts; a dated holdout whose answer exists only in a passage included in the state | noul and choice |
| Long-document probe | A rare string at the start, middle, or end of a pad, plus the pad without it; presence is the label | noul |

### Corpus-specific resolutions

- **SST-5:** the train split is in the mix so the ordinal head sees five levels. The SST-5 test split is not used to select checkpoints.
- **`dair-ai/emotion`:** entirely held out and absent from training.
- **BANKING77:** the train split teaches the \(k=77\) case. The official BANKING77 test split is not used to select checkpoints.

## Held-out sets

These sets are opened once:

- MASSIVE and XNLI languages that are not in the train split.
- The official BANKING77 test set, 3,080 examples.
- The toxic-chat test set.
- The prompt-injections test set, \(n=116\).
- The SST-5 test set.
- `dair-ai/emotion` in its entirety, because it is not in training.
- A two-pole rubric constructed so both ends of a ticket are present.
- The dated fact holdout.

## Vision training corpora

These corpora are used only for the vision checkpoint:

| Corpus | Role |
|--------|------|
| FUNSD | Form page image; choose whether a field is present and identify the page language |
| DocVQA | Page image plus a closed-label question; the answer is a short option list, not a generated span |
| Rico screenshots | UI state; choose the next action from a short menu |

The vision run also retains the text corpora. See [training.md](training.md) for the frozen vision encoder, projection, and light head update.

## From examples to a batch

`kane.data.collate.build_batch` converts examples into the tensors consumed by `run_train_step`. It pads within the batch while preserving the true option and level counts. Choice cardinality uses `choice_mask`; score cardinality uses `score_n_levels`. Neither temperature nor confidence should treat padded slots as real support.

The collate helper uses a whitespace-plus-hash tokenizer so tests remain hermetic. That tokenizer is a smoke-test path only. Full training uses the frozen `jhu-clsp/mmBERT-base` tokenizer and encoder described in [training.md](training.md).

For the resulting checkpoints and aliases, see [models.md](models.md). The request-level answer shapes are in [architecture.md](architecture.md), and installation is in the [repository README](../README.md).
