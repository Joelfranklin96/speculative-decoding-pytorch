# Speculative Decoding in PyTorch

A from-scratch implementation of speculative decoding and its main variants.

The repository implements four decoding strategies over the same target model: three speculative
drafters and an autoregressive baseline. It compares them on throughput, acceptance rate, and
distributional correctness.

| Decoder                  | Drafter                                  | Extra cost per drafted token |
| ------------------------ | ---------------------------------------- | ---------------------------- |
| Autoregressive           | none                                     | —                            |
| Draft-target speculation | a smaller trained transformer            | one draft forward pass       |
| N-gram speculation       | an add-k smoothed count table            | negligible (assumed zero)    |
| Medusa self-speculation  | extra heads on the target's hidden state | one MLP evaluation           |

### How the metrics are computed

- **Throughput** is reported as *tokens per target pass*: the number of generated tokens divided by
  the number of forward passes through the target model. Plain decoding scores exactly 1.00. The
  *simulated speedup* divides tokens per pass by `1 + γ·c`, where `γ` is the draft length and `c`
  is the `draft_cost` (the assumed cost of one drafted token relative to one target forward pass).
- **Acceptance rate** is accepted draft tokens divided by examined draft tokens. Verification stops
  at the first rejection, so draft tokens after a rejection are never examined and do not count
  against the drafter.
- **Distributional correctness** is the total variation (TV) distance `½ · Σ |p(x) − p̂(x)|` between
  the target's exact next-token distribution `p` and the empirical distribution `p̂` of the first
  token a decoder emits, estimated from 1,500 independent runs at a fixed prefix. An empirical
  distribution is estimated from observed samples: each token’s probability is its observed count
  divided by the total number of samples. A TV of 0 means the distributions are identical; a TV of 1
  means they share no probability mass.

## Why speculative decoding works

Autoregressive LLM decoding is often memory-bandwidth bound: producing one token costs a full forward pass
regardless of how predictable that token is. Speculative decoding proposes `gamma` tokens cheaply,
scores all of them in a *single* target pass, and then accepts a prefix of the proposal using a
rejection rule that leaves the target's output distribution **exactly** unchanged.

A draft token `x` proposed with probability `q(x)` is accepted with probability `min(1, p(x)/q(x))`.
On the first rejection the token is resampled from the normalized residual `max(0, p - q)`, and the
round ends. If the entire draft is accepted, a bonus token is sampled from the extra distribution the
target pass already produced. The result is a decoder that emits between 1 and `gamma + 1` tokens per target pass.

Assuming a constant conditional acceptance probability `α` at each draft position, the expected
number of tokens per verification pass is the geometric sum

```
E[tokens per pass] = (1 - α^(γ+1)) / (1 - α)
```

The benchmark compares this prediction (using the measured acceptance rate) with measured tokens per pass.

## Measured results

The results below use `python benchmark.py` with seed 0, a 20-token prompt, and 150 generated tokens,
except where averages over multiple seeds are reported. Before decoding, the benchmark trains the
small target and draft transformers on a synthetic character-level corpus and trains the Medusa heads
on the frozen target model. The small models and short training runs make CPU training practical;
actual runtime depends on the hardware.

### Throughput and acceptance

| Decoder         | Draft length | Target passes | Tokens / pass | Acceptance rate | Draft cost per round | Simulated speedup | Speedup, mean of 10 seeds |
| --------------- | ------------ | ------------: | ------------: | --------------: | -------------------: | ----------------: | ------------------------: |
| Autoregressive  | —            |           150 |          1.00 |             N/A |                 0.00 |             1.00× |                     1.00× |
| Draft-target    | γ = 4        |            83 |          1.81 |            0.46 |                 0.32 |             1.37× |                     1.34× |
| N-gram (4-gram) | γ = 4        |            94 |          1.60 |            0.39 |                 0.00 |         **1.60×** |                 **1.59×** |
| Medusa          | k = 4 heads  |            90 |          1.67 |            0.41 |                 0.08 |             1.54× |                     1.40× |

Acceptance rate is N/A for autoregressive decoding because it drafts nothing, so there is nothing to
accept or reject. Draft cost per round is `γ·c`, using an assumed per-token cost `c` of 0.08 target
passes for the draft transformer, 0 for the n-gram lookup and 0.02 for a Medusa head. The last column
repeats each decoder over ten decoding seeds. The ranking holds, but seed 0 is a favorable run for
Medusa, so its average is lower than the single-run figure.

### Draft length sweep

Each row is a separate draft-target run, with the small draft transformer proposing γ tokens for the
target to verify:

| Draft length γ | Acceptance rate α | Measured tokens / pass | Predicted `(1 − α^(γ+1)) / (1 − α)` |
| -------------: | ----------------: | ---------------------: | ----------------------------------: |
|              1 |              0.49 |                   1.49 |                                1.49 |
|              2 |              0.42 |                   1.61 |                                1.60 |
|              4 |              0.46 |                   1.81 |                                1.80 |
|              8 |              0.46 |                   1.83 |                                1.84 |

### Distributional correctness

The benchmark scans candidate 20-token prefixes from the corpus and selects the one where the draft
and target next-token distributions differ most. At that prefix it compares three distributions against the target's exact
next-token distribution `p`:

| Comparison                             | What is measured                                                                                                                                                    | TV vs target |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------- | -----------: |
| Draft vs target                        | The draft model's exact distribution `q`, with no sampling. This is how wrong the drafter is before verification, so it is the gap the rejection rule has to close. |        0.905 |
| Verified speculative samples vs target | The first token emitted by 1,500 full draft-and-verify rounds.                                                                                                      |        0.005 |
| Accept-everything vs target            | The first token from 1,500 rounds that accept every draft token without verification.                                                                               |        0.906 |

Accepting everything is simply sampling from the draft, so it inherits the draft's error (0.906
against 0.905). The verified samples land at 0.005, consistent with sampling noise from a 1,500-draw estimate
of the theoretically exact rejection sampler.

### Key observations

- **Correctness comes from the rejection rule, not the drafter.** Even with a drafter that is 0.905
  TV away from the target, verified output matches the target to within sampling noise.
- **The two experiments demonstrate different properties of speculative decoding:**
  - **Distribution check:** Speculative decoding maintains the target model's output distribution
    through probabilistic verification.
  - **Gamma experiment:** Increasing the draft length improves forward-pass efficiency, but with
    diminishing returns. Choosing an appropriate `gamma` is therefore an important inference
    optimization decision.
- **Raw tokens per pass is the wrong objective.** The draft transformer has the highest acceptance
  but the lowest simulated speedup among the speculative methods once its forward passes are charged.
  The n-gram table, whose draft cost is assumed to be zero, wins the workload despite a lower
  acceptance rate.

**Acceptance rate order (seed 0):** Draft-target > Medusa > N-gram

**Simulated speedup order:** N-gram > Medusa > Draft-target > Autoregressive

This illustrates an important inference engineering principle: **maximizing acceptance rate does not
necessarily maximize inference speedup.**

<details>
<summary>Full benchmark output</summary>

```
plain decoding: 150 tokens in 150 target passes, 1.00 tokens per pass, acceptance N/A

draft-target (gamma 4): 150 tokens in 83 target passes, 1.81 tokens per pass, acceptance 0.46
  distribution check at the prefix where draft and target disagree most:
    Total Variation (TV) of draft vs target = 0.905
    TV of verified speculative samples vs target = 0.005
    TV of accept-everything samples vs target = 0.906
  acceptance and tokens per pass by draft length:
    gamma 1: acceptance 0.49, 1.49 tokens per pass (formula 1.49)
    gamma 2: acceptance 0.42, 1.61 tokens per pass (formula 1.60)
    gamma 4: acceptance 0.46, 1.81 tokens per pass (formula 1.80)
    gamma 8: acceptance 0.46, 1.83 tokens per pass (formula 1.84)

n-gram draft (4-gram table, gamma 4): 150 tokens in 94 target passes, 1.60 tokens per pass, acceptance 0.39
medusa (4 heads, loss 3.30 -> 1.60): 150 tokens in 90 target passes, 1.67 tokens per pass, acceptance 0.41

simulated speedup with per-token draft costs 0.08 (model), 0.00 (n-gram), 0.02 (medusa):
  plain        tokens/pass  1.00  draft cost 0.00  speedup 1.00x
  draft-target tokens/pass  1.81  draft cost 0.32  speedup 1.37x
  ngram        tokens/pass  1.60  draft cost 0.00  speedup 1.60x
  medusa       tokens/pass  1.67  draft cost 0.08  speedup 1.54x
  best method on this workload: ngram
```

</details>

## Project layout

The package is layered strictly bottom-up — each layer imports only from the ones below it, so there
are no circular imports:

```
speculative_decoding/
  sampling.py              temperature sampling and argmax one-hots
  data/
    corpus.py              synthetic Markov-chain corpus
    tokenizer.py           character-level tokenizer
  models/
    transformer.py         TransformerBlock, TinyGPT (KV-cached decoder-only model)
    medusa.py              MedusaHeads, k multi-horizon prediction heads
    ngram.py               NgramModel, add-k smoothed count table and drafter
  training/
    batching.py            next-token and multi-horizon window sampling
    language_model.py      train_lm, make_models
    medusa.py              train_medusa on frozen hidden states
  decoding/
    autoregressive.py      generate, the one-token-per-pass baseline
    drafting.py            draft_tokens, model_draft_fn
    verification.py        verify_tokens, the exact rejection sampler
    speculative.py         speculative_generate, ngram_speculation
    medusa.py              medusa_draft, medusa_generate
  analysis/
    metrics.py             throughput, acceptance, total variation
    distribution.py        empirical distribution tests
    benchmarks.py          cross-method comparison and speedup table
benchmark.py               end-to-end entry point
tests/                     35 unit and statistical tests
```

Every drafter — the neural model, the n-gram table, the Medusa heads — exposes the same
`f(prefix, gamma) -> (ids, probs)` interface, so `speculative_generate` is written once and reused.

## Getting started

```bash
pip install -r requirements.txt
python benchmark.py
```

`benchmark.py` accepts `--seed`, `--prompt-len`, `--tokens` and `--gamma`.

Using the library directly:

```python
import torch
from speculative_decoding import make_models, model_draft_fn, speculative_generate, tokens_per_pass

tokenizer, data, target, draft = make_models(seed=0)
prompt = data[:20]

gen = torch.Generator().manual_seed(0)
tokens, stats = speculative_generate(
    target, model_draft_fn(draft, gen=gen), prompt, n=150, gamma=4, gen=gen
)

print(tokenizer.decode(tokens))
print(f"{tokens_per_pass(tokens, stats):.2f} tokens per target pass")
```

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

## License

Released under the [MIT License](LICENSE).
