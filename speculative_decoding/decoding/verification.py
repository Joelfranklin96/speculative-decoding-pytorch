"""Exact rejection sampling that keeps speculative output identical to the target's distribution."""

import torch

from speculative_decoding.sampling import sample_from


def verify_tokens(target_probs, draft_ids, draft_probs, gen=None):
    """Accept drafts with probability min(1, p/q), resampling the residual on the first rejection.

    Returns the verified tokens, which include a bonus token when the whole draft is accepted,
    together with the number of accepted draft tokens.
    """
    gamma = draft_probs.shape[0]
    tokens = []
    n_accepted = 0

    for position, draft_id in enumerate(draft_ids):
        token_id = draft_id.item()
        target_prob = target_probs[position][token_id].item()
        draft_prob = draft_probs[position][token_id].item()

        if torch.rand((), generator=gen) < min(1, target_prob / draft_prob):
            tokens.append(token_id)
            n_accepted += 1
        else:
            residual = torch.clamp(target_probs[position] - draft_probs[position], min=0)
            tokens.append(sample_from(residual / residual.sum(), gen))
            break

    if n_accepted == gamma:
        tokens.append(sample_from(target_probs[gamma], gen))

    return tokens, n_accepted
