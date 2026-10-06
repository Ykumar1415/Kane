# Training

Kane trains the distribution it returns: the simplex \(q\) for choice and score, or \(P(\mathrm{yes})\) for noul. The objective is direct proper scoring through that distribution. There is no sampled action, logit noise, policy gradient, or group baseline.

This page covers targets, losses, calibration, run configuration, and release gates. Dataset construction is in [data.md](data.md); network details are in [architecture.md](architecture.md).

## Targets and proper scoring

Let \(\pi\) be the target distribution:

- Use annotator vote share when annotators disagree.
- Use a point mass when the label is certain.
- Do not turn an uncertain item into a one-hot target.
- Do not use model-written labels or one external teacher model's distribution as the target.

Log loss and Brier score are each strictly proper. Their sum is also strictly proper: it reweights the same minimizer rather than adding a second one.

Arithmetic, exact counts, and string spans are computed by the caller. They are not training questions.

## Primitive losses

### Noul

For predicted yes-probability \(q\) and target \(\pi\):

\[
L_{\mathrm{noul}} = -\bigl(\pi\log q + (1-\pi)\log(1-q)\bigr) + (q-\pi)^2.
\]

### Choice

For a predicted simplex \(q\) and target simplex \(\pi\):

\[
L_{\mathrm{choice}} = -\sum_j \pi_j\log q_j + \|q-\pi\|_2^2.
\]

### Score

The ordinal objective starts with log loss and Brier terms, then adds ranked probability score (RPS) for a unimodal target and an entropy penalty on the lower-component gate:

\[
\mathrm{RPS}(q,\pi) = \frac{1}{L-1}\sum_{i=0}^{L-2}
\bigl(F_q(i)-F_\pi(i)\bigr)^2,
\]

\[
L_{\mathrm{score}} = -\sum_j\pi_j\log q_j + \|q-\pi\|^2
+ \beta\cdot\mathbf{1}_{\mathrm{unimodal}}\cdot\mathrm{RPS}
+ \gamma H(\alpha).
\]

RPS is applied only when \(\pi\) is unimodal. \(H(\alpha)\) discourages the second ordinal component from participating unless the likelihood needs it.

## Isotonic residual

On a training batch with at least 64 scalar predictions:

1. Fit an isotonic map from predicted probability to observed outcome.
2. Detach that map from the gradient.
3. Add the positive part of the **batch-mean** Brier gap between the predictions and the mapped predictions.

The positive part wraps the batch mean, not each row. This term says that if a monotone recalibration still improves the batch, the head is not finished. It is a training-batch term; the decision that calibration is complete is made on the calibration split, not on the batches used for fitting.

## Batch and step implementation

Two current helpers make the training path explicit:

- `kane.data.collate.build_batch` pads a sequence of examples into tensors. It carries the true option count through `choice_mask` and the true level count through `score_n_levels`, so temperature and confidence do not treat padding as support.
- `kane.train.step.run_train_step` runs the forward pass, combines the applicable primitive losses, performs backward propagation, clips gradients, and takes the optimizer step. It also implements the early-head training coin and records the number of blocks run.

The collate helper's whitespace-plus-SHA-256 tokenizer is for hermetic smoke tests. It is not a training path. Full training uses the frozen backbone's tokenizer and encoder, and the network is a `DecisionModel` configured by `TowerConfig`.

## Cardinality temperature and early-exit thresholds

The forward pass uses:

\[
T(\mathrm{type},k) = \operatorname{softplus}(a_{\mathrm{type}} + b_{\mathrm{type}}\log k).
\]

The fitting order is:

1. Fit \(a\) and \(b\) last, on the calibration split only.
2. Freeze every other weight during that fit.
3. Freeze the resulting temperature parameters afterward.

The trainer performs a short version of this fit and writes the values under `cardinality` in `temperature.json`. The same file retains the scalar per-primitive grid-search result under `scalar_temperature`, along with the split name. The scalar grid is a record, not a substitute for the cardinality fit.

The early-exit threshold \(\tau(\mathrm{type},k)\) is not fit yet. During early-head training, a random fraction of steps stops after block 1 and still takes the proper-score loss. At serve time, the threshold replaces the coin. See [architecture.md](architecture.md) for the early-exit mechanics.

## Optimization order

1. Start from a published multilingual encoder near 1B parameters. Do not pretrain the tower from scratch.
2. Freeze that encoder and fit the option-set head and score components on the text checkpoint.
3. Unfreeze the encoder at a small learning rate only if a held-out fact quiz remains weak.
4. Use the calibration split only for \(T(\mathrm{type},k)\) and \(\tau(\mathrm{type},k)\). The current implementation fits \(T\); \(\tau\) remains unfitted.
5. Build the vision checkpoint from the same text tower. Keep the vision encoder frozen, train the projection into the token stream, and apply only a light head update on image decisions. Do not retrain the text tower from scratch for images.

## Running the supplied configs

The configuration files are:

- `src/kane/train/configs/base.yaml`
- `src/kane/train/configs/kane-text-1.0.0.yaml`
- `src/kane/train/configs/kane-vision-1.0.0.yaml`

The two release configs are full runs: one epoch, no row cap, CUDA, and frozen `jhu-clsp/mmBERT-base` with its tokenizer. The vision file also loads frozen SigLIP2 and keeps the text corpora in the mix so the head does not forget text questions.

Install and launch training with:

```bash
uv sync --extra train
uv run kane-train --config src/kane/train/configs/kane-text-1.0.0.yaml
uv run kane-train --config src/kane/train/configs/kane-vision-1.0.0.yaml
```

Checkpoints are written under `src/kane/train/checkpoints/`.

The text loader streams rows from each corpus and can apply a per-corpus cap. The supplied full-run files set `max_examples_per_corpus: null`, so they do not cap rows. Calibration examples are diverted out of the training stream. After optimization, the trainer writes scalar and cardinality temperature information beside the checkpoint. The training objective remains proper scoring, including log loss and Brier terms on the simplex.

Evaluation is exposed as `uv run kane-eval`. The checks below define what a release evaluation must establish; no measured accuracy is claimed in these docs.

## Release checks

Before a release, run all of these checks:

1. **Rare-string probe.** Test at 4k and 17k tokens, with the string at the start, middle, and end, and also test the pad with the string removed.
2. **Two-pole rubric.** Confirm mass can occupy both ends. The expectation may sit in the middle while the middle level keeps little mass.
3. **Fact quiz.** Compare states with and without the supporting passage.
4. **MASSIVE and XNLI.** Measure accuracy and ECE in English and at least ten other languages. A language near chance must not sit at \(C\) near 1.
5. **Choice cardinality.** Test \(k=3\) and \(k=77\), and check \(C\) by hand against its formula.
6. **Router.** A text request goes to the text checkpoint; the same text plus an image goes to vision; an explicit `model` overrides both.
7. **Warm latency.** Measure on one GPU for text and text plus one image, at 512 and 8k tokens. The pair-count table in [architecture.md](architecture.md) is an attention-cost comparison, not a latency table.

The split policy behind these checks is in [data.md](data.md), and checkpoint naming is in [models.md](models.md).
