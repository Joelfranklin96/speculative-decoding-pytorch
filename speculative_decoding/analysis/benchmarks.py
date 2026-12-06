"""Head-to-head comparisons of the decoding strategies and the simulated speedup table."""

import torch

from speculative_decoding.analysis.metrics import (
    acceptance_rate,
    expected_tokens_per_pass,
    simulated_speedup,
    tokens_per_pass,
)
from speculative_decoding.decoding.autoregressive import generate
from speculative_decoding.decoding.drafting import model_draft_fn
from speculative_decoding.decoding.medusa import medusa_generate
from speculative_decoding.decoding.speculative import ngram_speculation, speculative_generate


def acceptance_by_gamma(target, draft, prompt, n, gammas, gen_seed=0):
    """Measure acceptance and tokens per pass for each draft length, next to the closed form."""
    results = {}

    for gamma in gammas:
        gen = torch.Generator().manual_seed(gen_seed)
        draft_fn = model_draft_fn(draft, temperature=1.0, gen=gen)
        tokens, stats = speculative_generate(
            target, draft_fn, prompt, n, gamma=gamma, temperature=1.0, gen=gen
        )
        alpha = acceptance_rate(stats)

        results[gamma] = {
            "alpha": alpha,
            "measured": tokens_per_pass(tokens, stats),
            "formula": expected_tokens_per_pass(alpha, gamma),
        }

    return results


def compare_drafters(target, draft, ngram, prompt, n, gamma=4, seed=0):
    """Compare tokens per pass for the neural drafter against the n-gram table."""
    ngram_gen = torch.Generator().manual_seed(seed)
    ngram_tokens, ngram_stats = ngram_speculation(target, ngram, prompt, n, gamma, ngram_gen)

    model_gen = torch.Generator().manual_seed(seed)
    draft_fn = model_draft_fn(draft, temperature=1.0, gen=model_gen)
    model_tokens, model_stats = speculative_generate(
        target, draft_fn, prompt, n, gamma=gamma, temperature=1.0, gen=model_gen
    )

    return {
        "model": tokens_per_pass(model_tokens, model_stats),
        "ngram": tokens_per_pass(ngram_tokens, ngram_stats),
    }


def run_all_methods(target, draft, ngram, heads, prompt, n, gamma=4, seed=0):
    """Decode the same prompt with every strategy; return (name, tokens, stats, gamma) rows."""
    gen = torch.Generator().manual_seed(seed)
    plain_tokens, passes = generate(target, prompt, n, gen=gen)
    plain_stats = {
        "target_passes": passes,
        "rounds": passes,
        "drafted": 0,
        "examined": 0,
        "accepted": 0,
    }

    gen = torch.Generator().manual_seed(seed)
    draft_fn = model_draft_fn(draft, gen=gen)
    speculative_tokens, speculative_stats = speculative_generate(
        target, draft_fn, prompt, n, gamma=gamma, gen=gen
    )

    gen = torch.Generator().manual_seed(seed)
    ngram_tokens, ngram_stats = ngram_speculation(target, ngram, prompt, n, gamma=gamma, gen=gen)

    gen = torch.Generator().manual_seed(seed)
    medusa_tokens, medusa_stats = medusa_generate(target, heads, prompt, n, gen=gen)

    return [
        ("plain", plain_tokens, plain_stats, 0),
        ("draft-target", speculative_tokens, speculative_stats, gamma),
        ("ngram", ngram_tokens, ngram_stats, gamma),
        ("medusa", medusa_tokens, medusa_stats, heads.k),
    ]


def speedup_table(rows, draft_costs):
    """Format one summary line per decoding strategy with its simulated speedup."""
    lines = []

    for name, tokens, stats, gamma in rows:
        measured = tokens_per_pass(tokens, stats)
        draft_cost = draft_costs[name]
        speedup = simulated_speedup(measured, gamma, draft_cost)
        lines.append(
            f"{name:12s} tokens/pass {measured:5.2f}  "
            f"draft cost {gamma * draft_cost:4.2f}  speedup {speedup:4.2f}x"
        )

    return lines


def best_method(lines):
    """Return the strategy name with the highest speedup in a formatted table."""
    best_name = None
    best_speedup = float("-inf")

    for line in lines:
        parts = line.split()
        name = parts[0]
        speedup = float(parts[-1].rstrip("x"))

        if speedup > best_speedup:
            best_speedup = speedup
            best_name = name

    return best_name
