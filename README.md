<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tamislabs/tamis/main/assets/logo-dark.png">
    <img src="https://raw.githubusercontent.com/tamislabs/tamis/main/assets/logo-light.png" height="56" alt="Tamis">
  </picture>
</h1>

[![PyPI](https://img.shields.io/pypi/v/tamis)](https://pypi.org/project/tamis/)
[![Downloads](https://img.shields.io/pypi/dm/tamis)](https://pypistats.org/packages/tamis)
[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20model-tamislabs%2Ftamis-yellow)](https://huggingface.co/tamislabs/tamis)
<!-- arXiv badge once the paper has an id: [![arXiv](https://img.shields.io/badge/arXiv-XXXX.XXXXX-b31b1b)](https://arxiv.org/abs/XXXX.XXXXX) -->
[![License: MIT](https://img.shields.io/badge/license-MIT-blue)](https://github.com/tamislabs/tamis/blob/main/LICENSE)

**Question-aware, extractive context compression for LLMs.**

Give Tamis the question and the context you retrieved. It keeps only what that question needs, copied word for word
from your text, so your LLM reads a tenth of the tokens and nothing is reworded or made up.

<p align="center">
  <img src="https://raw.githubusercontent.com/tamislabs/tamis/main/assets/demo.gif" width="560" alt="A help-centre page drops into a copper sieve; Tamis marks the words that answer “Can I export my data as a CSV file?”, the page sinks through the mesh, and only those words stay on it.">
</p>

```bash
pip install tamis
```

On Linux without a GPU, install the CPU-only PyTorch build first. It skips about 2 GB of CUDA libraries:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`

```python
from tamis import compress

out = compress("What is the refund window for annual plans?", passages)   # passages: a list of strings, or one long document
prompt = f"Context:\n{out}\n\nQuestion: What is the refund window for annual plans?"
```

That's it. No API key, nothing leaves your machine, and the model (one 149M-parameter encoder) is downloaded once on
first use, then loaded from the Hugging Face cache.

From eight help-centre articles (600 tokens), at `ratio=5` Tamis keeps 118 tokens
([examples/quickstart.py](https://github.com/tamislabs/tamis/blob/main/examples/quickstart.py)):

```text
Plans and pricing: Larkspur Notes has three plans. … Team costs $12 per seat a month, billed annually only, and adds shared notebooks,

Refunds: Monthly plans can be cancelled at any time; you keep access until the end of the paid month and are not charged again, but partial months are not refunded. Annual plans can be refunded in full within 30 days of purchase or renewal. After 30 days, an annual plan … but no refund … Refunds go back to the original payment method and usually arrive within 5 to 10 business days.
```

Every kept piece points back to its place in your text: `out.spans` holds `(passage, start, end)` character ranges,
for example the range in passage 1 that reads exactly "Annual plans can be refunded in full within 30 days of purchase
or renewal."

## Why Tamis

- **It reads the question.** Tamis keeps what *this* question needs, not what looks important in general.
- **Every kept word is yours.** Kept text is copied verbatim; ` … ` marks where text was left out, and
  `out.spans` points every kept piece back to its place in your text, so answers can cite their source.
- **It never breaks your app.** If anything goes wrong, you get your input back unchanged (`out.skipped` says why).
  Inputs that are small or already within budget are returned as they are.
- **Same output after weight updates.** Each release loads the exact weights commit it was tested with; pass
  `revision=` (or `--revision`) to choose another.
- **Local and private.** Runs on CPU, Apple GPU or CUDA. No telemetry.

## Results

How many of a reader LLM's full-context answers stay right after compression, on questions written for documents
newer than any model's training data (reader Qwen3-4B-Instruct-2507; every method gets the same token budget, except that LongLLMLingua goes over it).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/tamislabs/tamis/main/assets/results-dark.png">
  <img src="https://raw.githubusercontent.com/tamislabs/tamis/main/assets/results-light.png" width="720" alt="Line chart: at 4× to 100× fewer tokens Tamis keeps 97.2% to 89.2% of full-context answers, close to gold evidence alone (96.8% to 94.2%); at 100× Comp-H keeps 71.3%, Semantic Highlight 67.8%, OpenProvence en-gte 67.5%, the gte reranker 62.8%, LongLLMLingua 30.4% (with more tokens than the budget) and Provence 22.9%.">
</picture>

| | 4× | 10× | 20× | 50× | 100× |
|---|---|---|---|---|---|
| **Tamis** (149M) | **97.2** | **96.4** | **95.2** | **94.0** | **89.2** |
| Comp-H (597M) | 96.1 | 93.8 | 91.7 | 87.4 | 71.3 |
| Semantic Highlight, Zilliz (567M) | 94.0 | 91.8 | 88.1 | 82.9 | 67.8 |
| OpenProvence en-gte (149M) | 96.0 | 94.1 | 92.5 | 83.2 | 67.5 |
| gte reranker, sentences (149M) | 96.1 | 94.0 | 90.4 | 82.4 | 62.8 |
| LongLLMLingua (Llama-2-7B, over budget from 20×) | 94.2 | 80.7 | 55.4 | 38.4 | 30.4 |
| LLMLingua-2 large (559M, not question-aware) | 42.6 | 17.1 | 7.3 | 2.5 | 0.5 |
| Gold evidence at the same budget | — | 96.8 | 96.9 | 95.9 | 94.2 |

881 questions. From 20× up, every gap to another compressor has p ≤ 0.003 (sign test). LongLLMLingua
(reimplemented) keeps more tokens than the budget from 20× up; its 100× point is a median of about 48×. At the size Comp-H picks for
itself, about 3% of the tokens, the two tie. On 419 questions reworded to share few words with the evidence, Tamis
ties Comp-H at 10× (93.6 vs 91.9, not significant) and keeps all the evidence more often (98.1% vs 93.3%). More in
the [model card](https://huggingface.co/tamislabs/tamis); a paper is in preparation.

The test questions above are not public. To check Tamis yourself,
[benchmarks/](https://github.com/tamislabs/tamis/tree/main/benchmarks) has scripts that rerun our LongBench numbers
(the same answers on all 300 questions in our check) and score Tamis, or any compressor you add, on your own
questions the way ours were scored.

## Use it your way

**Retrieval pipelines.** Pass what your retriever returned, best first: strings, `{"title": ..., "text": ...}` dicts,
or LangChain, LlamaIndex or Haystack documents. Titles help: they are kept in front of the kept text.

```python
out = compress(question, [{"title": d.title, "text": d.body} for d in hits], ratio=10)
out.passages     # kept text per input passage ('' where nothing was kept)
out.spans        # (passage, start, end) ranges of your text
```

**Long documents.** Pass the whole document as one string; Tamis splits it into chunks the way it was
tested, and maps the result back.

**Budgets in your LLM's tokens.** Give a ratio (`ratio=10`) or a token budget (`target_tokens=800`), counted with your
model's tokenizer:

```python
compress(question, passages, target_tokens=800, tokenizer="gpt-4o")      # needs tiktoken
compress(question, passages, ratio=10, tokenizer="Qwen/Qwen3-4B-Instruct-2507")
compress(question, passages, ratio=10, tokenizer=lambda s: my_count(s))
```

**In a server.** Load once at startup so no request waits for the model:

```python
from tamis import Tamis

tamis = Tamis(tokenizer="gpt-4o")          # loads (and on first run downloads) the model now
out = tamis.compress(question, passages, ratio=10)
```

One `Tamis` runs model passes in `compress()`: give each thread its own, or share one behind a lock.
`min_input_tokens` (default 0: every input is compressed) and `fail_open` (default `True`: on an error the input
comes back unchanged) work on `Tamis(...)` and on `compress(...)` alike.

**When nothing is relevant.** Every result carries `out.relevance`, from 0 to 1: the model's score for the best
sentence in the input. `out.relevant` says whether it reaches 0.5, the model's own "nothing here" point, learned in
training and not tuned on any test data. Pass `min_relevance=0.5` to get an empty result (`out.text == ""`,
`out.kept_tokens == 0`) below that point instead of a full budget of the least bad sentences; your app can then answer
"not found" or search again. With `min_relevance` set, every input is scored, also ones that are short or already fit
the budget.

It is off by default because it also drops some inputs that do hold the answer. On 15-passage retrieval pools with
questions written after training (846 with the answer, 615 with it removed that a reader could not answer), 0.5 caught
76% of the inputs without an answer and dropped 10% of those with one: 4% of questions as written, 22% of questions
reworded to share few words with the evidence. As a score it separates the two far better than the gte reranker's
best-sentence score (AUROC 0.92 vs 0.81). Measure the trade-off on your own data before you rely on it.

```python
out = tamis.compress(question, passages, ratio=10)
if not out.relevant:
    ...  # the model found nothing the question needs
```

**What was left out.** `out.spans` marks every kept piece, so everything else is what was left out. This helper
returns those ranges of your text, for example to show the cut text greyed out, or to send the text around a kept piece
when your app needs more of it:

```python
def left_out(out, texts):
    """(passage, start, end) ranges of your passages' text that the kept text leaves out."""
    kept = {}
    for p, s, e in out.spans:
        if s >= 0:                        # (p, -1, -1) is a title kept in front
            kept.setdefault(p, []).append((s, e))
    gaps = []
    for p, text in enumerate(texts):
        pos = 0
        for s, e in sorted(kept.get(p, [])):
            if s > pos:
                gaps.append((p, pos, s))
            pos = max(pos, e)
        if pos < len(text):
            gaps.append((p, pos, len(text)))
    return gaps
```

`texts` is each passage's text as you passed it (for dicts and documents, the text without the title). Kept and
left-out ranges never overlap and together cover every passage exactly; some left-out ranges are only the space
between two kept pieces.

**LangChain.** `pip install "tamis[langchain]"`

```python
from tamis.integrations.langchain import TamisRetriever

retriever = TamisRetriever(base_retriever=vector_store.as_retriever(search_kwargs={"k": 10}), ratio=10)
docs = retriever.invoke("What is the refund window for annual plans?")
```

`TamisCompressor` is the same as a document compressor, e.g. for `ContextualCompressionRetriever`
(`langchain_classic.retrievers` in LangChain 1.x).

**LlamaIndex.** `pip install "tamis[llama-index]"`

```python
from tamis.integrations.llama_index import TamisPostprocessor

query_engine = index.as_query_engine(similarity_top_k=10, node_postprocessors=[TamisPostprocessor(ratio=10)])
```

Both adapters take `min_relevance` too: with it, nothing comes back when nothing retrieved is relevant. Each kept
document or node carries `tamis_relevance` in its metadata.

**Command line.**

```bash
tamis -q "What is the refund window for annual plans?" -r 10 notes.txt other.txt
cat context.txt | tamis -q "What is the refund window for annual plans?" --json
tamis download            # fetch the model ahead of time (e.g. in a Docker build)
```

## The result

| Field | What |
|---|---|
| `str(out)`, `out.text` | the kept text, passages separated by a blank line |
| `out.passages` | kept text per input passage, aligned with your input |
| `out.spans` | `(passage, start, end)` character ranges of your text that were kept; a title kept in front is `(passage, -1, -1)` |
| `out.full_tokens`, `out.kept_tokens`, `out.saved_tokens` | token counts |
| `out.ratio` | the compression achieved, `full_tokens / kept_tokens` (the `ratio=` you pass is the target) |
| `out.skipped` | `None`, or why the input came back unchanged, one of: `"short"` (under `min_input_tokens`), `"fits"` (already within the budget), `"error: ..."` (with `fail_open`) |
| `out.relevance`, `out.relevant` | how strongly the input holds something the question needs, 0 to 1 (not a calibrated probability), and whether it reaches 0.5; `None` when the input was not scored (an error, or `"short"`/`"fits"` without `min_relevance`) |
| `out.passage_relevance` | the same per input passage, aligned with your input (`None` for an empty passage) |
| `out.to_dict()` | all of the above, JSON-ready |

`out.meta` holds timing details for debugging; it is not part of the stable API and may change in any release.

## Coding agents: tool outputs (experimental)

Pass a tool output as a dict with the tool's name. It is kept in whole lines, with its indentation, and ` … ` lines
mark what was left out:

```python
out = compress("Fix the failing test in parser.py", [{"text": pytest_log, "tool": "bash"}], ratio=10)
```

The query is what the agent is doing (the task, or its last step). Tamis was trained on tool outputs from open
coding-agent runs, but it has not been tested on held-out repositories or end to end in an agent yet. Treat this
use as experimental: the `"tool"` key's behaviour may change in a minor release.

Other tools work without a query: [rtk](https://github.com/rtk-ai/rtk) filters shell output with fixed rules per
command, and [Headroom](https://github.com/headroomlabs-ai/headroom) routes content by type and can give back the
originals. If you compare them with Tamis on agent work, compare the cost per solved task, not only the tokens removed.

## How it works

1. **Read together.** One encoder reads the question and all passages side by side (up to 4,096 tokens per window,
   more windows for longer inputs). Every word gets a score, and every sentence gets one.
2. **Pick word units.** Each sentence is cut into short units (a few content words with the small words around them).
   Each unit scores as its best word does, and the best units are kept until the budget is used. No hand-set rules
   adjust the scores: what gets kept is the model's call.
3. **Show them verbatim.** Kept units appear as written, with their punctuation and the passage title in front;
   inline code in backticks (`like_this()`) is kept whole, never cut in the middle.

## When to skip it

- **Small contexts.** Under a few hundred tokens there is little to save. Tamis compresses every input by default;
  set `min_input_tokens` (for example 300, counted with your `tokenizer` when you pass one) to return small inputs
  unchanged. A skipped input comes back whole, so it can be longer than `target_tokens`.
- **No question.** Tamis needs the question; it is not a general-purpose summarizer.
- **Untested inputs.** It was tested on English prose and technical prose (retrieved passages and long documents).
  Code files, JSON, tables and other languages have not been tested yet; agent tool outputs only on development
  data (above).
- **When less would do.** Tamis fills the budget you give it, even when little of the context is relevant; only
  when nothing is relevant can it return less (`min_relevance`, above).

## Development

```bash
pip install -e ".[test]"
pytest tests/test_basic.py      # a stand-in scorer: no model download
TAMIS_TEST_MODEL=tamislabs/tamis pytest tests/test_real_model.py   # the real weights: hash, scores, a compression
```

See [CONTRIBUTING.md](https://github.com/tamislabs/tamis/blob/main/CONTRIBUTING.md). Security reports: [SECURITY.md](https://github.com/tamislabs/tamis/blob/main/SECURITY.md).

## Citation

A paper is in preparation; a citation will be added when it is on arXiv. Until then, GitHub's "Cite this repository"
uses [CITATION.cff](https://github.com/tamislabs/tamis/blob/main/CITATION.cff).

## License

Code: MIT. Model weights ([tamislabs/tamis](https://huggingface.co/tamislabs/tamis)): Apache-2.0, fine-tuned from
`Alibaba-NLP/gte-reranker-modernbert-base`; dataset credits ship with the weights.
