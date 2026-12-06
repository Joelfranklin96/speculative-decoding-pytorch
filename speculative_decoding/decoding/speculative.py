"""Draft-then-verify decoding loop shared by the model and n-gram drafters."""

import torch
import torch.nn.functional as F

from speculative_decoding.decoding.verification import verify_tokens
from speculative_decoding.models.ngram import NgramModel


@torch.no_grad()
def speculative_generate(target, draft_fn, prompt, n, gamma=4, temperature=1.0, gen=None):
    """Run draft/verify rounds until n tokens exist; return (tokens, acceptance statistics)."""
    prompt_len = len(prompt)
    generated = 0
    target_passes = 0
    rounds = 0
    examined = 0
    accepted = 0

    while generated < n:
        draft_ids, draft_probs = draft_fn(prompt, gamma)
        extended = torch.cat((prompt, draft_ids), dim=0)

        logits, _ = target(extended.reshape(1, -1))
        logits = logits[0, len(prompt) - 1:, :]

        if temperature == 0:
            argmax_ids = torch.argmax(logits, dim=-1)
            target_probs = F.one_hot(argmax_ids, num_classes=logits.shape[1]).float()
        else:
            target_probs = torch.softmax(logits / temperature, dim=-1)

        tokens, n_accepted = verify_tokens(target_probs, draft_ids, draft_probs, gen)
        prompt = torch.cat((prompt, torch.tensor(tokens)), dim=0)

        accepted += n_accepted
        examined += n_accepted if n_accepted == gamma else n_accepted + 1
        generated += n_accepted + 1
        target_passes += 1
        rounds += 1

    stats = {
        "target_passes": target_passes,
        "rounds": rounds,
        "drafted": gamma * rounds,
        "examined": examined,
        "accepted": accepted,
    }

    return prompt[prompt_len:prompt_len + n].tolist(), stats


def ngram_speculation(target, ngram, prompt, n, gamma=4, gen=None):
    """Speculate against the target using a fitted n-gram table as the drafter."""
    draft_fn = ngram.draft_fn(gen=gen, greedy=False)

    return speculative_generate(target, draft_fn, prompt, n, gamma, temperature=1.0, gen=gen)


def prompt_lookup_model(prompt, n, vocab):
    """Fit an n-gram table on the prompt itself for prompt-lookup style drafting."""
    ngram = NgramModel(n, vocab)
    ngram.fit(prompt)

    return ngram
