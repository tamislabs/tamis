# Changelog

## 0.1.0

First release on PyPI. Needs `tamis>=0.1.0,<0.2` and `llama-index-core>=0.12,<0.15`; Python 3.10 to 3.13.

- `TamisPostprocessor`: a LlamaIndex node postprocessor that compresses all retrieved nodes together under one budget
  (`ratio` or `target_tokens`) and keeps the character spans in each node's metadata.
- Re-exports `tamis.integrations.llama_index`, so behaviour follows the installed `tamis`; misspelt options raise.
