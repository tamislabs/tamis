# langchain-tamis

LangChain integration for [Tamis](https://pypi.org/project/tamis/): question-aware, extractive compression of
retrieved documents. Tamis reads the query together with what your retriever returned and keeps only what the query
needs, word for word, so your LLM reads about a tenth of the tokens.

```bash
pip install langchain-tamis
```

## Retriever

Wrap any retriever. Retrieve generously; Tamis does the cutting.

```python
from langchain_tamis import TamisRetriever

retriever = TamisRetriever(base_retriever=vector_store.as_retriever(search_kwargs={"k": 10}), ratio=10)
docs = retriever.invoke("What is the refund window for annual plans?")
```

## Document compressor

```python
from langchain_tamis import TamisCompressor

compressor = TamisCompressor(ratio=10, tokenizer="gpt-4o")   # budgets counted in your LLM's tokens
docs = compressor.compress_documents(docs, "What is the refund window for annual plans?")
```

It also works as the `base_compressor` of `ContextualCompressionRetriever` (`langchain_classic.retrievers`).

## What you get back

- All documents are compressed together under one budget (`ratio=10`, or `target_tokens=800`), in retrieval order.
- Kept text is verbatim; ` … ` marks text left out. A metadata `title` is kept in front.
- Documents with nothing kept are dropped (`keep_empty=True` keeps them).
- Each document keeps its metadata and id, plus `tamis_spans` (character ranges of the original `page_content`) and
  `tamis_skipped` (`None`, or why the input came back unchanged: small input, already within budget, or an error).

Options (both classes): `ratio`, `target_tokens`, `tokenizer`, `model` (Hugging Face id or local folder), `device`,
`use_titles`, `keep_empty`, `min_input_tokens` (default 0: compress everything), or `tamis=` to share one loaded
`tamis.Tamis` (its own settings then apply). A misspelt option raises an error.
