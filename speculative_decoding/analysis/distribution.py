"""Empirical checks that verified speculation reproduces the target's next-token distribution."""

import torch

from speculative_decoding.analysis.metrics import total_variation
from speculative_decoding.decoding.drafting import draft_tokens
from speculative_decoding.decoding.verification import verify_tokens
from speculative_decoding.sampling import next_probs


@torch.no_grad()
def exact_next_probs(model, prefix, temperature=1.0):
    """Exact next-token distribution a model assigns to a 1-D prefix."""
    logits, _ = model(prefix.reshape(1, -1))

    return next_probs(logits[0, -1, :], temperature)


@torch.no_grad()
def first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False):
    """Empirical distribution of the first emitted token, with or without verification."""
    counts = {}

    for _ in range(n_samples):
        draft_ids, draft_probs = draft_tokens(draft, prefix, gamma=1, gen=gen)

        if accept_all:
            token_id = draft_ids[0].item()
        else:
            extended = torch.cat((prefix, draft_ids), dim=0)
            logits, _ = target(extended.reshape(1, -1))
            target_probs = torch.stack([
                next_probs(logits[0, position, :], temperature=1.0) for position in (-2, -1)
            ], dim=0)
            tokens, _ = verify_tokens(target_probs, draft_ids, draft_probs, gen=gen)
            token_id = tokens[0]

        counts[token_id] = counts.get(token_id, 0) + 1

    return torch.tensor([counts.get(token_id, 0) / n_samples for token_id in range(target.vocab)])


@torch.no_grad()
def hardest_prefix(target, draft, data, length=20, stride=50):
    """Find the window where the target and draft next-token distributions disagree most."""
    best_start = 0
    best_distance = 0
    start = 0
    prefix = data[start:start + length]

    while len(prefix) >= length:
        distance = total_variation(
            exact_next_probs(target, prefix, temperature=1.0),
            exact_next_probs(draft, prefix, temperature=1.0),
        )

        if distance > best_distance:
            best_start = start
            best_distance = distance

        start += stride
        prefix = data[start:start + length]

    return data[best_start:best_start + length]


def check_distribution(target, draft, prefix, n_samples=2000, gen=None):
    """Compare verified, accept-everything and raw-draft sampling against the exact target."""
    target_dist = exact_next_probs(target, prefix, temperature=1.0)
    speculative_dist = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=False)
    accept_all_dist = first_token_histogram(target, draft, prefix, n_samples, gen, accept_all=True)
    draft_dist = exact_next_probs(draft, prefix, temperature=1.0)

    return {
        "tv_speculative": total_variation(target_dist, speculative_dist),
        "tv_accept_all": total_variation(target_dist, accept_all_dist),
        "tv_draft": total_variation(target_dist, draft_dist),
    }
