"""Shared fixtures providing a small corpus and untrained model pair."""

import pytest
import torch

from speculative_decoding import CharTokenizer, MedusaHeads, TinyGPT, make_corpus


@pytest.fixture(scope="session")
def corpus():
    """A short deterministic corpus."""
    return make_corpus(n_sentences=40, seed=0)


@pytest.fixture(scope="session")
def tokenizer(corpus):
    """Character tokenizer fitted on the corpus."""
    return CharTokenizer(corpus)


@pytest.fixture(scope="session")
def data(corpus, tokenizer):
    """The corpus encoded as a flat tensor of token ids."""
    return torch.tensor(tokenizer.encode(corpus), dtype=torch.long)


@pytest.fixture(scope="session")
def target(tokenizer):
    """A small untrained target model in evaluation mode."""
    torch.manual_seed(0)
    model = TinyGPT(tokenizer.vocab, 32, 2, 4)
    model.eval()

    return model


@pytest.fixture(scope="session")
def draft(tokenizer):
    """A smaller untrained draft model in evaluation mode."""
    torch.manual_seed(1)
    model = TinyGPT(tokenizer.vocab, 16, 1, 2)
    model.eval()

    return model


@pytest.fixture(scope="session")
def heads(tokenizer, target):
    """Untrained Medusa heads sized for the target's hidden state."""
    torch.manual_seed(2)

    return MedusaHeads(target.d_model, tokenizer.vocab, 3)
