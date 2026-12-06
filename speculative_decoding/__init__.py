"""Speculative decoding implemented from scratch in PyTorch.

The package is layered bottom-up: `sampling` and `data` are dependency-free primitives,
`models` defines the transformer pair, Medusa heads and n-gram drafter, `training` fits
them, `decoding` implements the baseline and speculative loops, and `analysis` measures
throughput and verifies distributional correctness.
"""

from speculative_decoding.analysis import (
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
from speculative_decoding.data import CharTokenizer, make_corpus
from speculative_decoding.decoding import (
    draft_tokens,
    generate,
    medusa_draft,
    medusa_generate,
    model_draft_fn,
    ngram_speculation,
    prompt_lookup_model,
    speculative_generate,
    verify_tokens,
)
from speculative_decoding.models import MedusaHeads, NgramModel, TinyGPT, TransformerBlock
from speculative_decoding.sampling import next_probs, sample_from
from speculative_decoding.training import (
    get_batch,
    get_medusa_batch,
    make_models,
    train_lm,
    train_medusa,
)

__all__ = [
    "CharTokenizer",
    "MedusaHeads",
    "NgramModel",
    "TinyGPT",
    "TransformerBlock",
    "acceptance_by_gamma",
    "acceptance_rate",
    "best_method",
    "check_distribution",
    "compare_drafters",
    "draft_tokens",
    "exact_next_probs",
    "expected_tokens_per_pass",
    "first_token_histogram",
    "generate",
    "get_batch",
    "get_medusa_batch",
    "hardest_prefix",
    "make_corpus",
    "make_models",
    "medusa_draft",
    "medusa_generate",
    "model_draft_fn",
    "next_probs",
    "ngram_speculation",
    "prompt_lookup_model",
    "run_all_methods",
    "sample_from",
    "simulated_speedup",
    "speculative_generate",
    "speedup_table",
    "tokens_per_pass",
    "total_variation",
    "train_lm",
    "train_medusa",
    "verify_tokens",
]
