"""Tests for the tokenizer, transformer, n-gram table and Medusa heads."""

import torch

from speculative_decoding import CharTokenizer, NgramModel, make_corpus


def test_tokenizer_roundtrip(corpus, tokenizer):
    assert tokenizer.decode(tokenizer.encode(corpus)) == corpus
    assert tokenizer.vocab == len(set(corpus))


def test_tokenizer_ids_are_contiguous(tokenizer):
    assert sorted(tokenizer.stoi.values()) == list(range(tokenizer.vocab))


def test_corpus_is_deterministic():
    assert make_corpus(10, seed=7) == make_corpus(10, seed=7)
    assert make_corpus(10, seed=7) != make_corpus(10, seed=8)


def test_forward_shapes(target, data):
    ids = data[:12].reshape(1, -1)
    logits, cache, hidden = target(ids, return_hidden=True)

    assert logits.shape == (1, 12, target.vocab)
    assert hidden.shape == (1, 12, target.d_model)
    assert len(cache) == len(target.blocks)
    assert cache[0][0].shape[2] == 12


def test_kv_cache_matches_full_forward(target, data):
    ids = data[:16].reshape(1, -1)

    with torch.no_grad():
        full_logits, _ = target(ids)

        cached_logits, cache = target(ids[:, :10])
        for position in range(10, 16):
            cached_logits, cache = target(ids[:, position:position + 1], cache)

    assert torch.allclose(full_logits[0, -1], cached_logits[0, -1], atol=1e-5)


def test_attention_is_causal(target, data):
    ids = data[:12].reshape(1, -1).clone()

    with torch.no_grad():
        original, _ = target(ids)
        ids[0, -1] = (ids[0, -1] + 1) % target.vocab
        perturbed, _ = target(ids)

    assert torch.allclose(original[0, :-1], perturbed[0, :-1], atol=1e-6)
    assert not torch.allclose(original[0, -1], perturbed[0, -1], atol=1e-6)


def test_ngram_probs_are_normalized(data, tokenizer):
    ngram = NgramModel(4, tokenizer.vocab)
    ngram.fit(data)
    probs = ngram.probs(data[:10])

    assert probs.shape == (tokenizer.vocab,)
    assert torch.isclose(probs.sum(), torch.tensor(1.0), atol=1e-5)


def test_ngram_falls_back_to_uniform(tokenizer):
    ngram = NgramModel(4, tokenizer.vocab)
    probs = ngram.probs(torch.tensor([0], dtype=torch.long))

    assert torch.allclose(probs, torch.full((tokenizer.vocab,), 1 / tokenizer.vocab))


def test_ngram_greedy_draft_follows_counts(tokenizer):
    ngram = NgramModel(2, tokenizer.vocab)
    ngram.fit(torch.tensor([0, 1, 0, 1, 0, 1], dtype=torch.long))
    draft_ids, draft_probs = ngram.draft(torch.tensor([0], dtype=torch.long), gamma=3, greedy=True)

    assert draft_ids.tolist() == [1, 0, 1]
    assert draft_probs.shape == (3, tokenizer.vocab)


def test_medusa_heads_stack_predictions(heads, target, data):
    with torch.no_grad():
        _, _, hidden = target(data[:8].reshape(1, -1), return_hidden=True)
        logits = heads(hidden)

    assert logits.shape == (heads.k, 1, 8, heads.vocab)
