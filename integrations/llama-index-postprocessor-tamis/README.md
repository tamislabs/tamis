# llama-index-postprocessor-tamis

[Tamis](https://github.com/tamislabs/tamis) as a LlamaIndex node postprocessor. It reads the query and the retrieved
nodes together and keeps only the text the query needs, copied word for word, so your LLM reads about a tenth of the
tokens. Runs locally (CPU, Apple GPU or CUDA); no API key.

```bash
pip install llama-index-postprocessor-tamis
```

```python
from llama_index.postprocessor.tamis import TamisPostprocessor

query_engine = index.as_query_engine(
    similarity_top_k=10,
    node_postprocessors=[TamisPostprocessor(ratio=10)],
)
response = query_engine.query("What is the refund window for annual plans?")
```

All retrieved nodes are compressed together under one budget (`ratio=10`, or `target_tokens=800`), in retrieval
order, so Tamis can spend the budget where the answer is. Each node's text is replaced by what was kept from it,
verbatim, with ` … ` where text was left out; nodes with nothing kept are dropped (`keep_empty=True` keeps them) and
scores and metadata stay as they were. A node's `title` metadata, if present, helps Tamis read the node; it is not repeated in the kept text, because
LlamaIndex already shows metadata to the LLM. `node.metadata["tamis_spans"]` gives the kept character ranges of the
original text (hidden from the LLM and the embedder).

| Option | Default | What |
|---|---|---|
| `ratio` | 10 | keep about 1/ratio of the tokens |
| `target_tokens` | None | one token budget for all nodes together, instead of a ratio |
| `tokenizer` | None | count tokens like your LLM: `"gpt-4o"` (needs tiktoken), a Hugging Face tokenizer id, or a function |
| `model` | the published weights | a Hugging Face id or local folder |
| `device` | the fastest available | `"cuda"`, `"mps"` or `"cpu"` |
| `use_titles` | True | pass a node's `title` metadata to Tamis with its text |
| `keep_empty` | False | keep nodes with nothing kept, with empty text |
| `min_input_tokens` | 0 | return inputs of at most this many tokens unchanged (0: compress everything) |

The model (one 149M-parameter encoder) is downloaded on first use. Results and limits are in the
[Tamis README](https://github.com/tamislabs/tamis). The same class is available as
`tamis.integrations.llama_index.TamisPostprocessor` with `pip install "tamis[llama-index]"`.

License: MIT. Model weights: Apache-2.0.
