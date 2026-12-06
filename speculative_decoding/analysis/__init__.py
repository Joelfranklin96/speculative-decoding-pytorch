"""Metrics, distribution tests and benchmarks over the decoding strategies."""

from speculative_decoding.analysis.benchmarks import (
    acceptance_by_gamma,
    best_method,
    compare_drafters,
    run_all_methods,
    speedup_table,
)
from speculative_decoding.analysis.distribution import (
    check_distribution,
    exact_next_probs,
    first_token_histogram,
    hardest_prefix,
)
from speculative_decoding.analysis.metrics import (
    acceptance_rate,
    expected_tokens_per_pass,
    simulated_speedup,
    tokens_per_pass,
    total_variation,
)

__all__ = [
    "acceptance_by_gamma",
    "acceptance_rate",
    "best_method",
    "check_distribution",
    "compare_drafters",
    "exact_next_probs",
    "expected_tokens_per_pass",
    "first_token_histogram",
    "hardest_prefix",
    "run_all_methods",
    "simulated_speedup",
    "speedup_table",
    "tokens_per_pass",
    "total_variation",
]
