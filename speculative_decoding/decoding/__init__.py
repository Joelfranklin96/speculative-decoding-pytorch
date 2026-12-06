"""Decoding strategies: baseline sampling, draft-target speculation and self-speculation."""

from speculative_decoding.decoding.autoregressive import generate
from speculative_decoding.decoding.drafting import draft_tokens, model_draft_fn
from speculative_decoding.decoding.medusa import medusa_draft, medusa_generate
from speculative_decoding.decoding.speculative import (
    ngram_speculation,
    prompt_lookup_model,
    speculative_generate,
)
from speculative_decoding.decoding.verification import verify_tokens

__all__ = [
    "draft_tokens",
    "generate",
    "medusa_draft",
    "medusa_generate",
    "model_draft_fn",
    "ngram_speculation",
    "prompt_lookup_model",
    "speculative_generate",
    "verify_tokens",
]
