"""Throughput, acceptance and distance metrics derived from decoding statistics."""

import torch


def tokens_per_pass(tokens, stats):
    """Average number of emitted tokens per target forward pass."""
    return len(tokens) / stats["target_passes"]


def acceptance_rate(stats):
    """Fraction of examined draft tokens that verification accepted."""
    return stats["accepted"] / stats["examined"]


def expected_tokens_per_pass(alpha, gamma):
    """Closed-form tokens per pass for acceptance rate alpha and draft length gamma."""
    if alpha == 1:
        return gamma + 1

    return (1 - alpha ** (gamma + 1)) / (1 - alpha)


def simulated_speedup(measured_tokens_per_pass, gamma, draft_cost):
    """Speedup over plain decoding when each drafted token costs draft_cost target passes."""
    return measured_tokens_per_pass / (1 + gamma * draft_cost)


def total_variation(p, q):
    """Total variation distance between two discrete distributions."""
    return (0.5 * torch.sum(torch.abs(p - q))).item()
