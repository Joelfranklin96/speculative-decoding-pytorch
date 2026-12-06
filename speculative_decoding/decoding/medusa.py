"""Self-speculative decoding where the target's own heads produce the draft."""

import torch

from speculative_decoding.decoding.verification import verify_tokens
from speculative_decoding.sampling import next_probs, sample_from


@torch.no_grad()
def medusa_draft(heads, hidden_row, temperature=1.0, gen=None):
    """Sample one token from each head; return (ids (k,), probs (k, vocab))."""
    head_logits = heads(hidden_row.reshape(1, -1))
    draft_ids = torch.empty(0, dtype=torch.long)
    draft_probs = torch.empty(0, heads.vocab)

    for head_index in range(heads.k):
        probs = next_probs(head_logits[head_index, 0, :], temperature)
        draft_probs = torch.cat((draft_probs, probs.reshape(1, -1)), dim=0)
        draft_ids = torch.cat((draft_ids, torch.tensor([sample_from(probs, gen)])), dim=0)

    return draft_ids, draft_probs


@torch.no_grad()
def medusa_generate(target, heads, prompt, n, temperature=1.0, gen=None):
    """Decode with one target pass per round, drafting from the hidden state the pass produced."""
    prompt_len = len(prompt)
    hidden = None
    verified = None
    generated = 0
    target_passes = 0
    rounds = 0
    examined = 0
    accepted = 0

    while generated < n:
        verified_len = len(prompt)

        if hidden is None:
            logits, _, hidden = target(prompt.reshape(1, -1), return_hidden=True)
            next_id = sample_from(next_probs(logits[0, -1, :], temperature), gen)
            target_passes += 1
        else:
            next_id = verified[-1]

        draft_ids, draft_probs = medusa_draft(heads, hidden[0, -1, :], temperature=temperature, gen=gen)

        extended = torch.cat((prompt, torch.tensor([next_id]), draft_ids), dim=0)
        logits, _, hidden = target(extended.reshape(1, -1), return_hidden=True)
        target_probs = torch.stack([
            next_probs(logits[0, position, :], temperature)
            for position in range(verified_len, len(extended))
        ], dim=0)

        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen=gen)
        verified = torch.tensor(tokens)

        prompt = torch.cat((prompt, torch.tensor([next_id]), verified[:-1]), dim=0)
        hidden = hidden[:, :len(prompt), :]

        accepted += n_accepted
        examined += n_accepted if n_accepted == heads.k else n_accepted + 1
        generated += n_accepted + 1
        target_passes += 1
        rounds += 1

    stats = {
        "target_passes": target_passes,
        "rounds": rounds,
        "drafted": heads.k * rounds,
        "examined": examined,
        "accepted": accepted,
    }

    return prompt[prompt_len:prompt_len + n].tolist(), stats
