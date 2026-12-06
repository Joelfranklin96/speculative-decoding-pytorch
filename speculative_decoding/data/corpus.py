"""Synthetic corpus drawn from a sparse first-order Markov chain over a fixed vocabulary."""

import numpy as np

WORDS = [
    "alpha", "beta", "gamma", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa",
    "lambda", "mu", "nu", "xi", "omicron", "pi", "rho", "sigma", "tau", "upsilon",
    "phi", "chi", "psi", "omega", "tensor", "kernel", "cache", "token", "batch", "decode",
    "prefill", "draft", "verify", "accept", "reject", "sample", "layer", "head", "logit", "stream",
]

SUCCESSORS_PER_WORD = 3
CHAIN_FOLLOW_PROBABILITY = 0.9
MIN_SENTENCE_LENGTH = 5
MAX_SENTENCE_LENGTH = 10


def make_corpus(n_sentences=400, seed=0):
    """Generate a deterministic corpus of Markov-chain sentences as one string."""
    rng = np.random.default_rng(seed)
    successors = {
        word: rng.choice(len(WORDS), size=SUCCESSORS_PER_WORD, replace=False)
        for word in WORDS
    }

    sentences = []
    for _ in range(n_sentences):
        current_word = WORDS[rng.integers(len(WORDS))]
        words = [current_word]

        for _ in range(rng.integers(MIN_SENTENCE_LENGTH, MAX_SENTENCE_LENGTH)):
            if rng.random() < CHAIN_FOLLOW_PROBABILITY:
                current_word = WORDS[successors[current_word][rng.integers(SUCCESSORS_PER_WORD)]]
            else:
                current_word = WORDS[rng.integers(len(WORDS))]
            words.append(current_word)

        sentences.append(" ".join(words))

    return ". ".join(sentences) + "." if sentences else ""
