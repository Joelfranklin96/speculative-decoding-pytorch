"""A compact decoder-only transformer with KV-cached incremental decoding."""

import torch
import torch.nn as nn


class TransformerBlock(nn.Module):
    """Pre-norm causal self-attention followed by an MLP, with optional KV reuse."""

    def __init__(self, d_model, n_heads):
        """Create the normalization, projection and MLP sublayers for one block."""
        super().__init__()
        self.n_heads = n_heads
        self.attn_norm = nn.LayerNorm(d_model)
        self.mlp_norm = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.mlp = nn.Sequential(
            nn.Linear(d_model, 4 * d_model),
            nn.GELU(),
            nn.Linear(4 * d_model, d_model),
        )

    def _split_heads(self, projection, head_dim):
        """Reshape a (B, T, d_model) projection into (B, n_heads, T, head_dim)."""
        batch_size, seq_len, _ = projection.shape
        return projection.reshape(batch_size, seq_len, self.n_heads, head_dim).transpose(1, 2)

    def forward(self, x, kv=None):
        """Attend over cached plus current positions; return (output, updated key/value pair)."""
        batch_size, seq_len, d_model = x.shape
        head_dim = d_model // self.n_heads

        queries, keys, values = torch.split(self.qkv(self.attn_norm(x)), d_model, dim=-1)
        queries = self._split_heads(queries, head_dim)
        keys = self._split_heads(keys, head_dim)
        values = self._split_heads(values, head_dim)

        if kv is not None:
            cached_keys, cached_values = kv
            keys = torch.cat((cached_keys, keys), dim=2)
            values = torch.cat((cached_values, values), dim=2)

        cached_len = keys.shape[2] - seq_len
        scores = torch.matmul(queries, keys.transpose(2, 3)) / head_dim**0.5
        causal_mask = torch.tril(
            torch.ones(seq_len, cached_len + seq_len, device=x.device), diagonal=cached_len
        ) == 0
        scores = scores.masked_fill(causal_mask, float("-inf"))

        attention = torch.softmax(scores, dim=-1)
        context = torch.matmul(attention, values)
        context = context.transpose(1, 2).reshape(batch_size, seq_len, d_model)

        x = x + self.proj(context)
        x = x + self.mlp(self.mlp_norm(x))

        return x, (keys, values)


class TinyGPT(nn.Module):
    """Decoder-only language model with learned absolute positions and a KV cache."""

    def __init__(self, vocab, d_model, n_layers, n_heads, max_len=512):
        """Build the embeddings, transformer stack and tied-free output head."""
        super().__init__()
        self.vocab = vocab
        self.d_model = d_model
        self.token_embedding = nn.Embedding(vocab, d_model)
        self.position_embedding = nn.Embedding(max_len, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads) for _ in range(n_layers)])
        self.final_norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab, bias=False)

    def forward(self, idx, cache=None, return_hidden=False):
        """Run (B, T) token ids through the stack, returning logits and the refreshed cache."""
        seq_len = idx.shape[-1]
        offset = 0 if cache is None else cache[0][0].shape[2]
        positions = torch.arange(offset, offset + seq_len, device=idx.device)

        x = self.token_embedding(idx) + self.position_embedding(positions)

        new_cache = []
        for layer_index, block in enumerate(self.blocks):
            x, layer_kv = block(x, None if cache is None else cache[layer_index])
            new_cache.append(layer_kv)

        hidden = self.final_norm(x)
        logits = self.head(hidden)

        if return_hidden:
            return logits, new_cache, hidden

        return logits, new_cache
