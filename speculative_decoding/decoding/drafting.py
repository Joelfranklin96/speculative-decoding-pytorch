"""Draft-model proposals for speculative decoding."""

import torch

from speculative_decoding.sampling import next_probs, sample_from


@torch.no_grad()
def draft_tokens(draft, prefix, gamma, temperature=1.0, gen=None):
    """Sample gamma tokens from the draft model with a KV cache; return (ids, per-step probs)."""
    draft_ids = torch.empty(0, dtype=torch.long)
    draft_probs = torch.empty((0, draft.vocab), dtype=torch.float32)
    step_input = prefix.reshape(1, -1)
    cache = None

    for _ in range(gamma):
        logits, cache = draft(step_input, cache)
        probs = next_probs(logits[0, -1, :], temperature)
        token_id = sample_from(probs, gen)

        draft_ids = torch.cat((draft_ids, torch.tensor([token_id])), dim=0)
        draft_probs = torch.cat((draft_probs, probs.reshape(1, -1)), dim=0)
        step_input = torch.tensor([[token_id]])

    return draft_ids, draft_probs


def model_draft_fn(draft, temperature=1.0, gen=None):
    """Bind a draft model into the f(prefix, gamma) drafter interface."""
    def drafter(prefix, gamma):
        return draft_tokens(draft, prefix, gamma, temperature, gen)

    return drafter
