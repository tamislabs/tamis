# Benchmarks

Scripts to check Tamis yourself. Nothing is sent anywhere except the downloads named below.

| Script | What it does |
|---|---|
| `longbench.py` | Reproduces the paper's LongBench numbers (Tamis at 2,000 tokens and at 10x) |
| `evaluate.py` | Scores Tamis, and any compressor you add, on your own questions, the way the paper's fresh sets were scored |
| `speed.py` | Times model load and `compress()` at several input sizes on your machine |

The reader in both evaluation scripts is Qwen3-4B-Instruct-2507 with greedy decoding (about 8 GB in bfloat16). On a
Mac with `mlx-lm` installed it runs through MLX, as the paper's runs did; elsewhere it runs with PyTorch
(`transformers`). Other backends and dtypes can change a few answers.

## LongBench

```bash
pip install git+https://github.com/tamislabs/tamis huggingface_hub mlx-lm        # Mac
pip install git+https://github.com/tamislabs/tamis huggingface_hub transformers  # elsewhere
python benchmarks/longbench.py                    # Tamis at 2,000 tokens and at 10x
python benchmarks/longbench.py --arms tamis@2000t,tamis@10x,full,none
```

It downloads LongBench's `data.zip` (about 114 MB, from the Hugging Face dataset `zai-org/LongBench`) once, picks the
paper's 300 questions (50 from each of the six English question-answering tasks, in a fixed hash order; the script
checks their ids), splits each context into passages as the paper did, compresses with Tamis, reads with the reader
using LongBench's own prompts and answer lengths, and scores LongBench's QA-F1. It prints the six-task mean for the
267 clean rows the paper quotes (33 rows whose question or document a leak check found in Tamis's training text are
left out; their ids are in the script) and for all 300, next to the paper's numbers:

| Rows | Full context | No context | Tamis, 2,000 tokens | Tamis, 10x |
|---|---|---|---|---|
| 267 clean | 39.4 | 17.5 | 40.3 | 41.4 |
| all 300 | 40.3 | 17.5 | 41.9 | 42.5 |

The two Tamis arms take about an hour on a laptop GPU; the full-context arm reads up to 32,000 tokens per question
and takes several hours. Reads go to `longbench_results.jsonl`, and a rerun resumes from it.

LongBench predates the reader, and its multi-document tasks come from HotpotQA, 2WikiMultihopQA and MuSiQue, whose
training splits are in Tamis's training data. The paper uses it for comparison with published work only.

## Your own questions

```bash
python benchmarks/evaluate.py questions.jsonl
python benchmarks/evaluate.py questions.jsonl --arms full,none,tamis@4x,tamis@10x,tamis@2000t
python benchmarks/evaluate.py questions.jsonl --method mine=my_module:compress --arms full,none,tamis@10x,mine@10x
```

Each line of `questions.jsonl` holds `question`, `answers` (a list of acceptable answers, or one string) and either
`passages` (a list of strings, such as `"Title: text"`) or `context` (one string):

```json
{"question": "Who trained the horse?", "answers": ["Jane Doe"], "passages": ["Race report: ...", "Stable notes: ..."]}
```

Answers are graded without a judge, as in the paper: correct if the answer's token F1 with a reference is at least
0.5, or if the answer contains a reference. The summary gives each arm's accuracy on all rows and on the counted rows
(right with the full context and wrong without any, the paper's denominator), its share of the full context's
accuracy, its median compression, how many inputs went over the budget, and Tamis's wins and losses against each other
arm with an exact sign test.

`--method name=module:function` adds your own compressor. It is called as `function(question, passages,
target_tokens)` and returns the kept passages (or one string). It gets the same budget as Tamis, counted in the
reader's tokens, and its output is counted the same way and never cut.

The paper's fresh test sets are not public, so their numbers cannot be rerun; this script is the same scoring for
your own data. It uses the paper's prompt layout, with slightly different wording in the system turn.
