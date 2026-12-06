"""Corpus generation and tokenization."""

from speculative_decoding.data.corpus import WORDS, make_corpus
from speculative_decoding.data.tokenizer import CharTokenizer

__all__ = ["WORDS", "CharTokenizer", "make_corpus"]
