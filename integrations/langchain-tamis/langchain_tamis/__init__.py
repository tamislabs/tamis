"""LangChain integration for Tamis.

    from langchain_tamis import TamisRetriever
    retriever = TamisRetriever(base_retriever=vector_store.as_retriever(search_kwargs={"k": 10}), ratio=10)

The implementation lives in the tamis package (tamis.integrations.langchain); this package is the name LangChain users
look for, and keeps the dependency on langchain-core out of tamis itself.
"""
from tamis.integrations.langchain import TamisCompressor, TamisRetriever

__version__ = "0.1.0.dev0"
__all__ = ["TamisCompressor", "TamisRetriever", "__version__"]
