"""Tamis: question-aware, extractive context compression for LLMs.

    from tamis import compress
    out = compress("What is the refund window for annual plans?", passages, ratio=10)
    print(out)               # the kept text, verbatim from the passages
    print(out.ratio)         # achieved compression (input tokens / kept tokens)
"""
from .core import CompressResult, Tamis, compress, token_counter

__version__ = "0.1.0.dev0"
__all__ = ["Tamis", "compress", "CompressResult", "token_counter", "__version__"]
