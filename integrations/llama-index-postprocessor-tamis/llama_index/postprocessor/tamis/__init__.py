"""LlamaIndex integration for Tamis.

    from llama_index.postprocessor.tamis import TamisPostprocessor
    query_engine = index.as_query_engine(similarity_top_k=10, node_postprocessors=[TamisPostprocessor(ratio=10)])

The implementation lives in the tamis package (tamis.integrations.llama_index); this package is the name LlamaIndex users
look for, and keeps the dependency on llama-index-core out of tamis itself.
"""
from tamis.integrations.llama_index import TamisPostprocessor

__version__ = "0.1.0.dev0"
__all__ = ["TamisPostprocessor", "__version__"]
