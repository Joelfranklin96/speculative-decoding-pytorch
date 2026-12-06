"""Medusa-style prediction heads that let the target model draft for itself."""

import torch
import torch.nn as nn


class MedusaHeads(nn.Module):
    """k independent MLP heads predicting tokens 2..k+1 ahead from a shared hidden state."""

    def __init__(self, d_model, vocab, k):
        """Create k residual-free MLP heads over a d_model-dimensional hidden state."""
        super().__init__()
        self.d_model = d_model
        self.vocab = vocab
        self.k = k
        self.heads = nn.ModuleList([
            nn.Sequential(nn.Linear(d_model, d_model), nn.SiLU(), nn.Linear(d_model, vocab))
            for _ in range(k)
        ])

    def forward(self, hidden):
        """Stack per-head logits into (k, *hidden.shape[:-1], vocab)."""
        return torch.stack([head(hidden) for head in self.heads], dim=0)
