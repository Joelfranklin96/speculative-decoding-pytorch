"""Tests for baseline decoding, drafting, verification and the speculative loops."""

import torch

from speculative_decoding import (
    draft_tokens,
    generate,
    medusa_draft,
    medusa_generate,
    model_draft_fn,
    next_probs,
    ngram_speculation,
    NgramModel,
    prompt_lookup_model,
    speculative_generate,
    total_variation,
    verify_tokens,
)


def test_generate_uses_one_pass_per_token(target, data):
    tokens, passes = generate(target, data[:10], 12, gen=torch.Generator().manual_seed(0))

    assert len(tokens) == 12
    assert passes == 12


def test_generate_is_reproducible(target, data):
    first = generate(target, data[:10], 8, gen=torch.Generator().manual_seed(0))
    second = generate(target, data[:10], 8, gen=torch.Generator().manual_seed(0))

    assert first == second


def test_greedy_decoding_is_deterministic(target, data):
    first, _ = generate(target, data[:10], 8, temperature=0)
    second, _ = generate(target, data[:10], 8, temperature=0)

    assert first == second


def test_draft_tokens_shapes(draft, data):
    draft_ids, draft_probs = draft_tokens(draft, data[:10], 5, gen=torch.Generator().manual_seed(0))

    assert draft_ids.shape == (5,)
    assert draft_probs.shape == (5, draft.vocab)
    assert torch.allclose(draft_probs.sum(dim=-1), torch.ones(5), atol=1e-5)


def test_draft_tokens_cache_matches_recomputation(draft, data):
    prefix = data[:10]
    cached_ids, _ = draft_tokens(draft, prefix, 6, gen=torch.Generator().manual_seed(3))

    gen = torch.Generator().manual_seed(3)
    recomputed = prefix.clone()
    for _ in range(6):
        with torch.no_grad():
            logits, _ = draft(recomputed.reshape(1, -1))
        probs = next_probs(logits[0, -1, :], 1.0)
        token_id = torch.multinomial(probs, 1, generator=gen)
        recomputed = torch.cat((recomputed, token_id), dim=0)

    assert cached_ids.tolist() == recomputed[len(prefix):].tolist()


def test_verify_accepts_everything_when_models_agree():
    probs = torch.tensor([[0.2, 0.3, 0.5], [0.1, 0.1, 0.8]])
    draft_ids = torch.tensor([2, 1])
    target_probs = torch.cat((probs, torch.tensor([[0.0, 1.0, 0.0]])), dim=0)

    tokens, n_accepted = verify_tokens(target_probs, draft_ids, probs, torch.Generator().manual_seed(0))

    assert n_accepted == 2
    assert tokens[:2] == [2, 1]
    assert tokens[2] == 1


def test_verify_rejects_tokens_the_target_rules_out():
    draft_probs = torch.tensor([[0.0, 1.0]])
    target_probs = torch.tensor([[1.0, 0.0], [1.0, 0.0]])

    tokens, n_accepted = verify_tokens(
        target_probs, torch.tensor([1]), draft_probs, torch.Generator().manual_seed(0)
    )

    assert n_accepted == 0
    assert tokens == [0]


def test_verification_preserves_the_target_distribution():
    vocab = 6
    gen = torch.Generator().manual_seed(0)
    target_row = torch.softmax(torch.randn(vocab, generator=gen), dim=-1)
    draft_row = torch.softmax(torch.randn(vocab, generator=gen), dim=-1)
    target_probs = torch.stack([target_row, target_row], dim=0)
    draft_probs = draft_row.reshape(1, -1)

    counts = torch.zeros(vocab)
    n_samples = 20000
    for _ in range(n_samples):
        draft_id = torch.multinomial(draft_row, 1, generator=gen)
        tokens, _ = verify_tokens(target_probs, draft_id, draft_probs, gen)
        counts[tokens[0]] += 1

    assert total_variation(counts / n_samples, target_row) < 0.02
    assert total_variation(draft_row, target_row) > 0.05


def test_speculative_generate_emits_requested_tokens(target, draft, data):
    gen = torch.Generator().manual_seed(0)
    tokens, stats = speculative_generate(
        target, model_draft_fn(draft, gen=gen), data[:10], 24, gamma=4, gen=gen
    )

    assert len(tokens) == 24
    assert stats["target_passes"] == stats["rounds"]
    assert stats["target_passes"] < 24
    assert stats["drafted"] == 4 * stats["rounds"]
    assert 0 <= stats["accepted"] <= stats["examined"] <= stats["drafted"]


def test_speculative_matches_greedy_decoding(target, draft, data):
    prompt = data[:10]
    baseline, _ = generate(target, prompt, 16, temperature=0)
    speculative, _ = speculative_generate(
        target, model_draft_fn(draft, temperature=0), prompt, 16, gamma=4, temperature=0
    )

    assert speculative == baseline


def test_ngram_speculation_runs(target, data, tokenizer):
    ngram = NgramModel(4, tokenizer.vocab)
    ngram.fit(data)
    tokens, stats = ngram_speculation(
        target, ngram, data[:10], 20, gamma=4, gen=torch.Generator().manual_seed(0)
    )

    assert len(tokens) == 20
    assert stats["target_passes"] >= 1


def test_prompt_lookup_model_fits_the_prompt(tokenizer, data):
    prompt = data[:30]
    ngram = prompt_lookup_model(prompt, 3, tokenizer.vocab)

    assert ngram.n == 3
    assert ngram.counts


def test_medusa_draft_shapes(heads, target, data):
    with torch.no_grad():
        _, _, hidden = target(data[:10].reshape(1, -1), return_hidden=True)

    draft_ids, draft_probs = medusa_draft(heads, hidden[0, -1, :], gen=torch.Generator().manual_seed(0))

    assert draft_ids.shape == (heads.k,)
    assert draft_probs.shape == (heads.k, heads.vocab)


def test_medusa_generate_emits_requested_tokens(target, heads, data):
    tokens, stats = medusa_generate(
        target, heads, data[:10], 20, gen=torch.Generator().manual_seed(0)
    )

    assert len(tokens) == 20
    assert stats["drafted"] == heads.k * stats["rounds"]
    assert stats["target_passes"] == stats["rounds"] + 1
