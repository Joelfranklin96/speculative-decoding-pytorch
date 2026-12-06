"""Token-level sampling primitives shared by every decoding strategy."""

import torch
import torch.nn.functional as F


def sample_from(probs, gen=None):
    """Draw a single token id from a 1-D probability vector."""
    return torch.multinomial(probs, 1, generator=gen).item()


def next_probs(logits_row, temperature):
    """Turn a 1-D logit vector into a distribution, using a one-hot argmax at temperature 0."""
    if temperature == 0:
        argmax_id = torch.argmax(logits_row)
        return F.one_hot(argmax_id, num_classes=len(logits_row)).float()

    return torch.softmax(logits_row / temperature, dim=-1)
