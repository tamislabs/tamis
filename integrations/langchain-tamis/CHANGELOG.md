# Changelog

## 0.1.0

First release on PyPI. Needs `tamis>=0.1.0,<0.2` and `langchain-core>=0.3,<2`; Python 3.10 to 3.13.

- `TamisCompressor`: a LangChain document compressor that compresses all retrieved documents together under one
  budget (`ratio` or `target_tokens`) and keeps the character spans in each document's metadata.
- `TamisRetriever`: wraps any retriever and compresses what it returns (sync and async).
- Both re-export `tamis.integrations.langchain`, so behaviour follows the installed `tamis`; misspelt options raise.
