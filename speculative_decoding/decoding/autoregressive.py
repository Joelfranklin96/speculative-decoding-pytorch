"""Plain one-token-per-pass decoding, the baseline every speculative method is measured against."""

import torch

from speculative_decoding.sampling import next_probs, sample_from


@torch.no_grad()
def generate(model, prompt, n, temperature=1.0, gen=None):
    """Sample n tokens with a KV cache, one forward pass per token; return (tokens, passes)."""
    tokens = []
    cache = None
    step_input = prompt.reshape(1, -1)

    for _ in range(n):
        logits, cache = model(step_input, cache)
        probs = next_probs(logits[0, -1, :], temperature)
        token_id = sample_from(probs, gen)

        tokens.append(token_id)
        step_input = torch.tensor([[token_id]])

    return tokens, n
