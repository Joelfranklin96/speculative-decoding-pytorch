"""Random window sampling for next-token and multi-horizon training objectives."""

import torch


def get_batch(data, batch, seq_len, gen):
    """Sample (inputs, next-token targets) windows of shape (batch, seq_len) from a flat id tensor."""
    starts = torch.randint(0, len(data) - seq_len - 1, (batch,), generator=gen)
    inputs = torch.empty(batch, seq_len, dtype=torch.long)
    targets = torch.empty(batch, seq_len, dtype=torch.long)

    for row, start in enumerate(starts):
        inputs[row] = data[start:start + seq_len]
        targets[row] = data[start + 1:start + 1 + seq_len]

    return inputs, targets


def get_medusa_batch(data, batch, seq_len, k, gen):
    """Sample inputs (batch, seq_len) and targets (k, batch, seq_len) shifted 2..k+1 steps ahead."""
    starts = torch.randint(0, len(data) - seq_len - k - 2, (batch,), generator=gen)

    inputs = torch.stack([data[start:start + seq_len] for start in starts], dim=0)
    targets = torch.stack([
        torch.stack([data[start + 1 + offset:start + 1 + offset + seq_len] for start in starts], dim=0)
        for offset in range(1, k + 1)
    ], dim=0)

    return inputs, targets
