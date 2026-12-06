"""Training loop for the target and draft language models."""

import torch
import torch.nn as nn

from speculative_decoding.data.corpus import make_corpus
from speculative_decoding.data.tokenizer import CharTokenizer
from speculative_decoding.models.transformer import TinyGPT
from speculative_decoding.training.batching import get_batch

CORPUS_SENTENCES = 400
TARGET_ARCHITECTURE = {"d_model": 64, "n_layers": 2, "n_heads": 4}
DRAFT_ARCHITECTURE = {"d_model": 32, "n_layers": 1, "n_heads": 2}


def train_lm(model, data, steps, lr=3e-3, batch=32, seq_len=64, seed=0):
    """Train a language model with AdamW and clipped cross-entropy; return the per-step losses."""
    gen = torch.Generator(device="cpu").manual_seed(seed)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = []

    for _ in range(steps):
        inputs, targets = get_batch(data, batch, seq_len, gen)

        optimizer.zero_grad()
        logits, _ = model(inputs)
        loss = criterion(logits.reshape(-1, logits.shape[2]), targets.reshape(-1))
        losses.append(loss.item())

        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

    return losses


def make_models(seed=0, target_steps=300, draft_steps=300):
    """Build the corpus, tokenizer and the trained target/draft pair every experiment shares."""
    corpus = make_corpus(CORPUS_SENTENCES, seed)
    tokenizer = CharTokenizer(corpus)
    data = torch.tensor(tokenizer.encode(corpus), dtype=torch.long)

    torch.manual_seed(seed)
    target = TinyGPT(tokenizer.vocab, **TARGET_ARCHITECTURE, max_len=512)
    torch.manual_seed(seed + 1)
    draft = TinyGPT(tokenizer.vocab, **DRAFT_ARCHITECTURE)

    train_lm(target, data, target_steps, seed=seed)
    train_lm(draft, data, draft_steps, seed=seed)

    target.eval()
    draft.eval()

    return tokenizer, data, target, draft
