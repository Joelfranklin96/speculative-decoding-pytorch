"""End-to-end benchmark: train the models, run every decoder and print the speedup table.

Usage: python benchmark.py
"""

import argparse

import torch

from speculative_decoding import (
    MedusaHeads,
    NgramModel,
    acceptance_by_gamma,
    acceptance_rate,
    best_method,
    check_distribution,
    generate,
    hardest_prefix,
    make_models,
    medusa_generate,
    model_draft_fn,
    ngram_speculation,
    run_all_methods,
    speculative_generate,
    speedup_table,
    tokens_per_pass,
    train_medusa,
)

DRAFT_COSTS = {"plain": 0.0, "draft-target": 0.08, "ngram": 0.0, "medusa": 0.02}
NGRAM_ORDER = 4
MEDUSA_HEADS = 4
MEDUSA_STEPS = 150
DISTRIBUTION_SAMPLES = 1500


def parse_args():
    """Parse the command-line options controlling prompt length, output length and seed."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=0, help="seed for training and decoding")
    parser.add_argument("--prompt-len", type=int, default=20, help="prompt length in tokens")
    parser.add_argument("--tokens", type=int, default=150, help="tokens to generate per method")
    parser.add_argument("--gamma", type=int, default=4, help="draft length per speculative round")

    return parser.parse_args()


def report_baseline(tokenizer, target, prompt, n_tokens, seed):
    """Decode one token per pass and print the throughput floor."""
    gen = torch.Generator().manual_seed(seed)
    tokens, passes = generate(target, prompt, n_tokens, gen=gen)

    print(
        f"plain decoding: {len(tokens)} tokens in {passes} target passes, "
        "1.00 tokens per pass, acceptance N/A"
    )
    print(f"  sample: {tokenizer.decode(tokens[:60])!r}")


def report_draft_target(target, draft, data, prompt, n_tokens, gamma, seed):
    """Run draft-target speculation and check that verification preserves the target output."""
    gen = torch.Generator().manual_seed(seed)
    tokens, stats = speculative_generate(
        target, model_draft_fn(draft, gen=gen), prompt, n_tokens, gamma=gamma, gen=gen
    )

    print(
        f"\ndraft-target (gamma {gamma}): {len(tokens)} tokens in {stats['target_passes']} "
        f"target passes, {tokens_per_pass(tokens, stats):.2f} tokens per pass, "
        f"acceptance {acceptance_rate(stats):.2f}"
    )

    prefix = hardest_prefix(target, draft, data)
    distances = check_distribution(
        target, draft, prefix, n_samples=DISTRIBUTION_SAMPLES,
        gen=torch.Generator().manual_seed(seed),
    )

    print("  distribution check at the prefix where draft and target disagree most:")
    print(f"    Total Variation (TV) of draft vs target = {distances['tv_draft']:.3f}")
    print(f"    TV of verified speculative samples vs target = {distances['tv_speculative']:.3f}")
    print(f"    TV of accept-everything samples vs target = {distances['tv_accept_all']:.3f}")

    print("  acceptance and tokens per pass by draft length:")
    table = acceptance_by_gamma(target, draft, prompt, n_tokens, [1, 2, 4, 8])
    for value, row in table.items():
        print(
            f"    gamma {value}: acceptance {row['alpha']:.2f}, "
            f"{row['measured']:.2f} tokens per pass (formula {row['formula']:.2f})"
        )


def report_ngram(target, ngram, prompt, n_tokens, gamma, seed):
    """Run speculation with the n-gram drafter, which costs no forward passes."""
    gen = torch.Generator().manual_seed(seed)
    tokens, stats = ngram_speculation(target, ngram, prompt, n_tokens, gamma=gamma, gen=gen)

    print(
        f"\nn-gram draft ({NGRAM_ORDER}-gram table, gamma {gamma}): {len(tokens)} tokens in "
        f"{stats['target_passes']} target passes, {tokens_per_pass(tokens, stats):.2f} tokens per pass, "
        f"acceptance {acceptance_rate(stats):.2f}"
    )


def report_medusa(target, heads, losses, prompt, n_tokens, seed):
    """Run self-speculation with the trained Medusa heads."""
    gen = torch.Generator().manual_seed(seed)
    tokens, stats = medusa_generate(target, heads, prompt, n_tokens, gen=gen)

    print(
        f"medusa ({heads.k} heads, loss {losses[0]:.2f} -> {losses[-1]:.2f}): {len(tokens)} tokens in "
        f"{stats['target_passes']} target passes, {tokens_per_pass(tokens, stats):.2f} tokens per pass, "
        f"acceptance {acceptance_rate(stats):.2f}"
    )


def report_speedups(target, draft, ngram, heads, prompt, n_tokens, gamma, seed):
    """Print the simulated speedup of every strategy under per-token draft costs."""
    rows = run_all_methods(target, draft, ngram, heads, prompt, n_tokens, gamma=gamma, seed=seed)
    lines = speedup_table(rows, DRAFT_COSTS)

    print("\nsimulated speedup with per-token draft costs 0.08 (model), 0.00 (n-gram), 0.02 (medusa):")
    for line in lines:
        print(f"  {line}")
    print(f"  best method on this workload: {best_method(lines)}")


def main():
    """Train the models once and report every decoding strategy on a shared prompt."""
    args = parse_args()

    tokenizer, data, target, draft = make_models(seed=args.seed)
    prompt = data[:args.prompt_len]

    report_baseline(tokenizer, target, prompt, args.tokens, args.seed)
    report_draft_target(target, draft, data, prompt, args.tokens, args.gamma, args.seed)

    ngram = NgramModel(NGRAM_ORDER, tokenizer.vocab)
    ngram.fit(data)
    report_ngram(target, ngram, prompt, args.tokens, args.gamma, args.seed)

    torch.manual_seed(args.seed)
    heads = MedusaHeads(target.d_model, tokenizer.vocab, MEDUSA_HEADS)
    losses = train_medusa(target, heads, data, MEDUSA_STEPS)
    report_medusa(target, heads, losses, prompt, args.tokens, args.seed)

    report_speedups(target, draft, ngram, heads, prompt, args.tokens, args.gamma, args.seed)


if __name__ == "__main__":
    main()
