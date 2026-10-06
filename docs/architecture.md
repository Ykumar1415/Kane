# Architecture

Kane encodes a caller-provided state once, then answers every question in the request from that shared representation. It returns probability distributions, not generated text. This page describes the request contract, the readout heads, the windowed encoder, and the early-exit path. See the [documentation index](README.md) or the [repository README](../README.md) for installation and a complete HTTP example.

## Request and shared encoding

The request has three top-level fields:

| Field | Type | Meaning |
|-------|------|---------|
| `state` | A string, a JSON object, a list of strings, or one of those forms with an `images` array of image bytes | The input to encode once for the whole request |
| `questions` | A non-empty map | Caller-chosen question ids mapped to typed question objects |
| `model` | Optional string | `kane-text`, `kane-vision`, a versioned checkpoint id, or omitted so the router chooses |

All questions share one encoding of `state`. Question-map keys are returned with their answers and are not fed to the encoder. Image patches exist only on the vision path and count against the same context budget as text.

## Answer primitives

### Noul: binary probability

A noul asks a yes/no question. Its wire shape is:

```json
{ "type": "noul", "noul": 0.91 }
```

Here `noul` is \(P(\mathrm{yes})\) in \([0,1]\). A noul has no `confidence` field. One sigmoid produces the value. It is not tied to a choice unless the schema marks the pair as complements.

### Choice: a named-option simplex

A choice has \(2 \leq k \leq 255\) named options. Each option can have a description, including a null description. The answer is:

```json
{
  "type": "choice",
  "choice": "billing",
  "probabilities": {"billing": 0.96, "technical": 0.02, "sales": 0.01, "other": 0.01},
  "confidence": 0.947
}
```

The `probabilities` object is a simplex over the option names. `choice` is \(\arg\max_i q_i\), and `confidence` is \(C(q)\).

### Score: an ordinal distribution

A score has an ordered rubric with \(L\) levels, where \(2 \leq L \leq 10\), lowest first. Its answer is:

```json
{
  "type": "score",
  "score": 1.93,
  "legend": ["not urgent", "soon", "blocking"],
  "probabilities": {"0": 0.02, "1": 0.03, "2": 0.95},
  "confidence": 0.925
}
```

`legend` repeats the rubric in caller order. `probabilities` is a simplex over levels, keyed by level index. The scalar `score` is the expected level:

\[
E = \sum_i i\,q(i).
\]

## Confidence: a readout, not a training target

For a simplex \(q\) with \(k \geq 2\) support points, Kane defines:

\[
C(q) = \frac{k \cdot \max_i q_i - 1}{k - 1}.
\]

Because \(\max_i q_i\) lies between \(1/k\) and 1 on a simplex:

- \(C = 1\) exactly when \(q\) is a point mass.
- \(C = 0\) exactly when \(q\) is uniform.
- Values between those extremes measure how far the largest mass rises above uniform.

\(C\) is **serve-only**. It does not use the label, it is not a training objective, and it is computed after temperature scaling on the simplex returned to the caller. Noul does not use \(C\).

The implementation is named `certainty`: the tensor version lives in `kane.model.confidence`, and the scalar version used by serving and evaluation lives in `kane.eval.metrics`.

## Network path

`DecisionModel` in `kane.model.kane` implements the network, with architecture settings held by `TowerConfig` in `kane.model.config`. The forward path is:

```text
state text
  plus, only on kane-vision, frozen-encoder image patches
  projected into the token stream
        │
        ▼
pack to n tokens                           refuse if n > 32,768
        │
        ▼
windows of 128                             bidirectional attention inside a window
        │                                  a token is fully visible before summarization
        ▼
one latent per window                      each latent cross-attends its own window
        │
        ▼
latent bank                                c latents attend to one another
        │                                  every question reuses this bank
        ▼
early copy of the option-set head
        │
        ├─ every choice/score has C(q) ≥ τ   skip the remaining encoder blocks
        └─ any choice/score is interior      run the remaining blocks and full head
        ▼
full option-set head
        │
        ├── noul    one logit, sigmoid, returned as P(yes); no confidence
        ├── choice  softmax(z / T(choice, k)), then C(q)
        └── score   two CORN chains, an expectation over levels, then C(q)
```

The important sharing rule is that there is one state encoding per request, not one encoding per question. If another question arrives for the same state, the reusable representation is the bank of \(c\) latents.

There is no audio path. Counts, exact string spans, and tallies remain the caller's responsibility rather than becoming model questions.

### Windowed attention and the latent bank

The window width is \(w = 128\). The packed length \(n\) is padded to a multiple of \(w\), giving:

\[
c = \frac{n}{w}
\]

windows. Attention is full inside each window. A learned pooling query then produces one latent per window, that latent cross-attends into its own window, and the resulting bank performs attention across its \(c\) latents. There is no token-to-token \(n \times n\) attention layer.

For one layer, counting one query-key pair per entry, with no head multiplier and no MLP term:

| Term | Pair count |
|------|--------:|
| Attention inside all windows | \(c \cdot w^2 = nw\) |
| Latent-bank attention | \(c^2\) |
| Full \(n \times n\) attention, not used | \(n^2\) |

The latent-to-own-window cross-attention adds \(n\) pairs. It does not change the asymptotic ratio between windowed and full attention.

| \(n\) | Full \(n^2\) | Windowed plus bank \(nw + c^2\) | Ratio \(n^2/(nw+c^2)\) |
|------:|--------------:|----------------------------------:|-------------------------:|
| 4,096 | 16,777,216 | 525,312 | \(31.9\times\) |
| 32,768 | 1,073,741,824 | 4,259,840 | \(252\times\) |

Requests longer than 32,768 tokens are **refused**, not cropped. A token is fully visible inside its window before that window is summarized. If a held-out rare-string probe fails, widen \(w\); do not add an \(n \times n\) layer to compensate.

## Option-set head

Each option or question vector reads two memories:

1. The latent bank, which another question on the same state can reuse.
2. The token states, which let one query attend directly to every token for a rare string. This adds work linear in sequence length while token-to-token attention remains windowed.

For choice, the option vectors pass through a two-layer transformer set encoder with no position ids. Permuting the options permutes the logits and nothing else. The probabilities are:

\[
q = \operatorname{softmax}\!\left(\frac{z}{T(\mathrm{type}, k)}\right).
\]

The same readout rules apply to the other primitives: noul uses one logit through a sigmoid, while score uses the ordinal construction below. Two unmarked questions about a statement and its negation are not forced to have probabilities summing to 1.

### Score head: two CORN components

One ordinal chain defines conditional survival probabilities:

\[
\begin{aligned}
f_1 &= P(Y > 0), \\
f_r &= P(Y > r-1 \mid Y > r-2), \\
P(Y > r-1) &= \prod_{j=1}^{r} f_j.
\end{aligned}
\]

Differences between adjacent survival values give the mass on each level. A single chain is unimodal.

The score head mixes two chains. The upper component's location is constrained to sit above the lower component's:

\[
\mu_2 = \mu_1 + \operatorname{softplus}(\delta),
\]

\[
q = \alpha\,P(Y;\mu_1) + (1-\alpha)\,P(Y;\mu_2).
\]

\(\alpha\) weights the **lower** component. Softplus prevents the optimizer from swapping the component names. The reported score can also be written as a sum of survival probabilities:

\[
\mathbb{E}[Y] = \sum_j j\,q(j) = \sum_{i=0}^{L-2} P(Y>i).
\]

A single softmax can put most of its mass on a middle level when a state contains two poles. Two components can put mass at both ends while leaving the middle small.

## Cardinality temperature

The forward pass uses one \((a,b)\) pair for choice and one for score:

\[
T(\mathrm{type}, k) = \operatorname{softplus}(a_{\mathrm{type}} + b_{\mathrm{type}}\log k).
\]

This temperature divides the logits before the simplex is formed, and \(C(q)\) is computed afterward. The trainer fits \(a\) and \(b\) on the calibration split with every other weight frozen, then stores them under `cardinality` in `temperature.json`. The scalar per-primitive grid-search result remains in the same file. \(\tau\) is not fit yet. See [training.md](training.md) for the fitting order.

## Early exit

Early exit skips **later encoder blocks**. It does not skip a question, select a smaller model, invoke the router, or produce an "I don't know" answer.

After block 1, a cheap copy of the option-set head produces a readout for each question. If every choice and score has \(C(q) \geq \tau(\mathrm{type},k)\), the remaining encoder blocks do not run. One interior choice or score keeps the full stack active for the whole request. Noul has no \(C\) and does not supply a confidence gate.

There is no per-question encoder skip: that would encode the state more than once. During training, a random coin can stop a step after block 1, and the early head still receives the proper-score loss. Serving uses \(\tau\), not that coin. The threshold \(\tau\) is not fit yet.

Two consequences matter in practice:

- A two-pole score can have low \(C\) even when both poles are certain, so it does not exit early.
- A 77-way choice with \(\max q = 0.2\) has \(C \approx 0.19\), so it also stays on the full path.

The expected compute cost is:

\[
\mathbb{E}[\mathrm{cost}] = f \cdot \mathrm{cost}_1 + (1-f)\cdot\mathrm{cost}_{\mathrm{full}},
\]

where \(f\) is the fraction that exits after block 1. That fraction has not been measured, so no speedup is claimed.

An interior simplex is still returned to the caller, with low confidence.

## Language behavior

Both checkpoint families are multilingual. Language is not a route.

The vocabulary covers Latin, CJK, Devanagari, Hangul, Arabic, and other scripts in the training mix. A cheap script-histogram token may be prepended as a feature, but it does not switch between language-specific weights.

Do not substitute an English-only vocabulary. A tower that cannot read a script can still return a sharp simplex, and a confidence gate would then act on a guess. Equal accuracy across languages is not promised. Thin language slices should spread the simplex rather than collapse to a point mass; that is an evaluation requirement.

## Worked examples

The probabilities below illustrate simplex shapes, not measured results.

### 1. English JSON refund ticket: early exit

The state is an English JSON support ticket about a refund, sent to `kane-text` with four questions. Early exit fires.

| Question | Type | Illustrative output |
|----------|------|---------------------|
| `department` | choice, \(k=4\), argmax `billing` | \(\max q = 0.96 \Rightarrow C = (4\cdot0.96-1)/3 = 0.947\) |
| `urgency` | score, \(L=3\) | \(E \approx 1.93\), \(C \approx 0.925\) |
| `refund` | noul | \(q = 0.97\) |
| `phishing` | noul | \(q = 0.01\) |

Every choice/score confidence clears \(\tau\), so the later encoder blocks are skipped.

### 2. Hindi in Devanagari: the same questions

The state is now Hindi written in Devanagari, with the same question map and still `kane-text`. A script-histogram token is prepended. The simplex is wider: billing has \(\max q = 0.78\), giving \(C = (4\cdot0.78-1)/3 = 0.707\), and the refund noul is \(0.88\). Whether early exit fires depends on \(\tau(\mathrm{type},k)\).

### 3. A two-pole ticket

A calm opening is followed by a furious close. A three-level score has illustrative mass:

\[
q \approx (0.41,\ 0.08,\ 0.51),
\]

so

\[
E = 0\cdot0.41 + 1\cdot0.08 + 2\cdot0.51 = 1.10,
\qquad
C = \frac{3\cdot0.51-1}{2} = 0.265.
\]

The `payroll-blocked` noul is approximately \(0.96\). Early exit does not fire because the score confidence is low. Argmax is at the furious end; the mean is not the middle level, and the middle mass remains small.

### 4. An invoice image

The state contains an invoice page image, so the router selects `kane-vision` when `model` is omitted. Illustrative questions are `signed` (noul), `lang` (choice), and `total_present` (noul).

### 5. A long pad containing a rare codeword

The state is a pad of \(n = 16,384\) tokens, with the codeword at token 8000. There are \(c = 128\) windows. The pair count is:

\[
nw + c^2 = 2,097,152 + 16,384 = 2,113,536
\]

versus

\[
n^2 = 268,435,456.
\]

The presence noul is near \(0.99\). A fact absent from the pad is near \(0.5\); that interior fact blocks early exit for the entire request.

## Local no-weight implementation

Before released weights are available, serving uses the development path in `kane.model.untrained`. It constructs a small randomly initialized `DecisionModel` so the response schema is valid. Its outputs are not trained predictions. Routing and checkpoint ids are described in [models.md](models.md); training and evaluation data are in [training.md](training.md) and [data.md](data.md).
