"""Character-level tokenizer used by the target, draft and n-gram models."""


class CharTokenizer:
    """Maps the unique characters of a text to contiguous integer ids."""

    def __init__(self, text):
        """Build the id-to-character and character-to-id tables from text."""
        self.itos = sorted(set(text))
        self.stoi = {character: index for index, character in enumerate(self.itos)}

    def encode(self, s):
        """Convert a string into a list of token ids."""
        return [self.stoi[character] for character in s]

    def decode(self, ids):
        """Convert an iterable of token ids back into a string."""
        return "".join(self.itos[token_id] for token_id in ids)

    @property
    def vocab(self):
        """Number of distinct characters in the vocabulary."""
        return len(self.itos)
