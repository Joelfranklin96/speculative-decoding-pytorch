"""Add-k smoothed n-gram table used as a drafter that costs no forward passes."""

import torch

from speculative_decoding.sampling import sample_from


class NgramModel:
    """Counts next tokens per (n-1)-token context and drafts from the smoothed table."""

    def __init__(self, n, vocab, k=0.1):
        """Configure the context order, vocabulary size and add-k smoothing constant."""
        self.n = n
        self.vocab = vocab
        self.k = k
        self.counts = {}
        self.context_totals = {}

    def fit(self, ids):
        """Accumulate successor counts for every (n-1)-token context in a sequence of ids."""
        if isinstance(ids, torch.Tensor):
            ids = ids.tolist()

        for position in range(len(ids) - self.n + 1):
            context = tuple(ids[position:position + self.n - 1])
            next_id = ids[position + self.n - 1]
            successors = self.counts.setdefault(context, {})
            successors[next_id] = successors.get(next_id, 0) + 1
            self.context_totals[context] = self.context_totals.get(context, 0) + 1

    def probs(self, context):
        """Return the smoothed next-token distribution, uniform for short or unseen contexts."""
        if isinstance(context, torch.Tensor):
            context = context.tolist()

        if len(context) < self.n - 1:
            return torch.full((self.vocab,), 1 / self.vocab)

        context = tuple(context[-(self.n - 1):])
        successors = self.counts.get(context, {})
        total = self.context_totals.get(context, 0)
        denominator = total + self.k * self.vocab

        return torch.tensor([
            (successors.get(token_id, 0) + self.k) / denominator
            for token_id in range(self.vocab)
        ])

    def draft(self, prefix, gamma, gen=None, greedy=False):
        """Extend prefix by gamma tokens; return (ids (gamma,), probs (gamma, vocab))."""
        draft_ids = torch.empty(0, dtype=torch.long)
        draft_probs = torch.empty(0, self.vocab)

        for _ in range(gamma):
            probs = self.probs(prefix)
            token_id = torch.argmax(probs) if greedy else torch.tensor(sample_from(probs, gen))
            token_id = token_id.unsqueeze(0)

            prefix = torch.cat((prefix, token_id), dim=-1)
            draft_ids = torch.cat((draft_ids, token_id), dim=-1)
            draft_probs = torch.cat((draft_probs, probs.reshape(1, -1)), dim=0)

        return draft_ids, draft_probs

    def draft_fn(self, gen=None, greedy=False):
        """Bind the table into the f(prefix, gamma) drafter interface."""
        def drafter(prefix, gamma):
            return self.draft(prefix, gamma, gen, greedy)

        return drafter
