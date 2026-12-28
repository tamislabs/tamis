from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever

import langchain_tamis
from langchain_tamis import TamisCompressor, TamisRetriever


def test_all_imports():
    assert sorted(langchain_tamis.__all__) == sorted(["TamisCompressor", "TamisRetriever", "__version__"])


def test_types():
    assert issubclass(TamisCompressor, BaseDocumentCompressor)
    assert issubclass(TamisRetriever, BaseRetriever)
