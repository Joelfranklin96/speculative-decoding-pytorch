"""Tests for metrics, distribution checks and the benchmark table."""

import math

import torch

from speculative_decoding import (
    NgramModel,
    acceptance_by_gamma,
    acceptance_rate,
    best_method,
    check_distribution,
    compare_drafters,
    exact_next_probs,
    expected_tokens_per_pass,
    first_token_histogram,
    hardest_prefix,
    run_all_methods,
    simulated_speedup,
    speedup_table,
    tokens_per_pass,
    total_variation,
)

DRAFT_COSTS = {"plain": 0.0, "draft-target": 0.08, "ngram": 0.0, "medusa": 0.02}


def test_tokens_per_pass_and_acceptance_rate():
    stats = {"target_passes": 5, "examined": 20, "accepted": 12}

    assert tokens_per_pass(list(range(15)), stats) == 3.0
    assert acceptance_rate(stats) == 0.6


def test_expected_tokens_per_pass_matches_geometric_sum():
    alpha, gamma = 0.7, 4
    expected = sum(alpha**step for step in range(gamma + 1))

    assert math.isclose(expected_tokens_per_pass(alpha, gamma), expected, rel_tol=1e-9)
    assert expected_tokens_per_pass(1.0, gamma) == gamma + 1


def test_simulated_speedup_penalizes_expensive_drafts():
    assert simulated_speedup(3.0, 4, 0.0) == 3.0
    assert simulated_speedup(3.0, 4, 0.25) == 1.5


def test_total_variation_bounds():
    p = torch.tensor([0.5, 0.5])

    assert total_variation(p, p) == 0.0
    assert total_variation(torch.tensor([1.0, 0.0]), torch.tensor([0.0, 1.0])) == 1.0


def test_exact_next_probs_is_a_distribution(target, data):
    probs = exact_next_probs(target, data[:12])

    assert probs.shape == (target.vocab,)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_hardest_prefix_returns_a_window(target, draft, data):
    prefix = hardest_prefix(target, draft, data, length=12, stride=20)

    assert prefix.shape == (12,)


def test_first_token_histogram_sums_to_one(target, draft, data):
    histogram = first_token_histogram(
        target, draft, data[:10], 50, torch.Generator().manual_seed(0)
    )

    assert torch.isclose(histogram.sum(), torch.tensor(1.0), atol=1e-5)


def test_verified_speculation_is_closer_to_the_target_than_raw_drafting(target, draft, data):
    distances = check_distribution(
        target, draft, data[:12], n_samples=3000, gen=torch.Generator().manual_seed(0)
    )

    assert distances["tv_speculative"] < distances["tv_draft"]
    assert distances["tv_speculative"] < distances["tv_accept_all"]


def test_acceptance_by_gamma_reports_every_draft_length(target, draft, data):
    table = acceptance_by_gamma(target, draft, data[:10], 20, [1, 2, 4])

    assert set(table) == {1, 2, 4}
    for gamma, row in table.items():
        assert 0.0 <= row["alpha"] <= 1.0
        assert row["measured"] <= gamma + 1


def test_compare_drafters_reports_both_strategies(target, draft, data, tokenizer):
    ngram = NgramModel(4, tokenizer.vocab)
    ngram.fit(data)
    result = compare_drafters(target, draft, ngram, data[:10], 20)

    assert set(result) == {"model", "ngram"}
    assert all(value >= 1.0 for value in result.values())


def test_speedup_table_and_best_method(target, draft, heads, data, tokenizer):
    ngram = NgramModel(4, tokenizer.vocab)
    ngram.fit(data)
    rows = run_all_methods(target, draft, ngram, heads, data[:10], 20)
    lines = speedup_table(rows, DRAFT_COSTS)

    assert [row[0] for row in rows] == ["plain", "draft-target", "ngram", "medusa"]
    assert len(lines) == 4
    assert best_method(lines) in DRAFT_COSTS
    assert best_method(["plain  speedup 1.00x", "ngram  speedup 2.50x"]) == "ngram"
