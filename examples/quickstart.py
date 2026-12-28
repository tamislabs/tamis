"""Compress a few help-centre articles for one question and print what was kept. No LLM call, no API key.

    python examples/quickstart.py
"""
from sample_docs import DOCS, QUESTION

from tamis import compress

out = compress(QUESTION, DOCS, ratio=5)   # the first call downloads the model once (about 600 MB)

print(out)                                # the kept text, copied word for word
print()
print(f"{out.full_tokens} -> {out.kept_tokens} tokens ({out.ratio:.1f}x fewer), skipped: {out.skipped}")
for passage, start, end in out.spans:     # where each kept piece came from
    if start >= 0:
        print(f"  doc {passage}: {DOCS[passage]['text'][start:end]!r}")
