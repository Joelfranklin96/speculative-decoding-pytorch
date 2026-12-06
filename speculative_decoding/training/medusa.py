"""Training loop for Medusa heads on top of a frozen target model."""

import torch
import torch.nn.functional as F

from speculative_decoding.training.batching import get_medusa_batch


def train_medusa(target, heads, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    """Fit the heads to multi-step targets from the frozen model's hidden states; return losses."""
    gen = torch.Generator().manual_seed(seed)
    optimizer = torch.optim.AdamW(heads.parameters(), lr=lr)
    losses = []

    for _ in range(steps):
        inputs, targets = get_medusa_batch(data, batch, seq_len, heads.k, gen)

        with torch.no_grad():
            _, _, hidden = target(inputs, return_hidden=True)

        logits = heads(hidden)
        loss = F.cross_entropy(logits.reshape(-1, target.vocab), targets.reshape(-1))
        losses.append(loss.item())

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return losses
