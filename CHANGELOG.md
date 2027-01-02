# Changelog

## Unreleased

- Selection no longer adjusts the model's scores. Three hand-set rules are gone: a bonus for rare question words
  found as they are, a small penalty for later passages, and a penalty for assistant turns when the question is about
  the user. A unit now scores as its best word does. Reader accuracy was checked with and without the rules before
  removing them, and the numbers in this README are being re-measured with the new default.
- Inline code spans (text between a pair of backticks on one line) are never cut: a kept piece that starts or
  ends inside one now shows the whole span. On both test sets this showed no loss in reader accuracy, and every
  hand-checked span came out whole.
- README links to repository files are absolute, so they also work on the PyPI page.

## 0.1.0 (2026-12-30)

First public release. Python 3.10 to 3.13 (3.9 is past its end of life and is not supported).

- `compress(question, passages, ratio=10)` and `Tamis(...)`: question-aware, extractive compression with one
  149M-parameter encoder (weights: [tamislabs/tamis](https://huggingface.co/tamislabs/tamis), Apache-2.0).
- Budgets as a ratio or a token count, measured with your LLM's tokenizer (`tokenizer="gpt-4o"`, a Hugging Face id,
  or a function).
- Accepts strings, `{"title", "text"}` dicts, one long document, and LangChain, LlamaIndex or Haystack documents.
- `CompressResult` with the kept text, kept text per passage, character spans back into the input, token counts and
  `skipped` (why an input came back unchanged).
- `CompressResult.relevance`, `.relevant` and `.passage_relevance`: whether the input holds anything the question
  needs (the model's best sentence score, 0.5 = its own "nothing here" point). `min_relevance` on `Tamis` and
  `compress` (command line: `--min-relevance`) returns an empty result below it; default off.
- Fail-open by default: on any error the input is returned unchanged. `min_input_tokens` (default 0) and `fail_open`
  work on `Tamis`, `compress`, both adapters (`min_input_tokens`) and the command line (`--min-input-tokens`).
- Stable: the `CompressResult` fields listed in the README (relevance included) and the `skipped` values (`short`, `fits`, `error: ...`).
  Not stable: `CompressResult.meta` and the experimental `{"tool": ...}` input.
- The default weights are pinned to the Hugging Face commit this release was tested with; `revision=` and
  `--revision` load another.
- Command line: `tamis -q QUESTION [files]` and `tamis download`.
- LangChain retriever and document compressor (tested on langchain-core 0.3.50 and 1.9.6); LlamaIndex node
  postprocessor (tested on llama-index-core 0.14.26). Both take `tamis=` to share a loaded model, and a misspelt
  option raises an error.
- Tool outputs from coding agents (experimental): kept in whole lines.
