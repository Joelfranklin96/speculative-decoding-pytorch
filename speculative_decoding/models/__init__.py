"""Model definitions: the transformer pair, Medusa heads and the n-gram drafter."""

from speculative_decoding.models.medusa import MedusaHeads
from speculative_decoding.models.ngram import NgramModel
from speculative_decoding.models.transformer import TinyGPT, TransformerBlock

__all__ = ["MedusaHeads", "NgramModel", "TinyGPT", "TransformerBlock"]
