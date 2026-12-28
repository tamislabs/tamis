"""Compress retrieved passages with Tamis, then ask Claude.

    pip install tamis anthropic
    python examples/anthropic_claude.py
"""
import anthropic
from sample_docs import DOCS, QUESTION

from tamis import Tamis

tamis = Tamis()                     # load once at startup
client = anthropic.Anthropic()      # reads ANTHROPIC_API_KEY or an `ant auth login` profile

out = tamis.compress(QUESTION, DOCS, ratio=5)   # Claude's tokens can't be counted locally, so give a ratio

# The server-side fallback re-runs a refused request on another model; drop `betas` and `fallbacks` to opt out.
response = client.beta.messages.create(
    model="claude-opus-5-6",
    max_tokens=16000,
    output_config={"effort": "medium"},
    betas=["server-side-fallback-2026-07-01"],
    fallbacks="default",
    system="Answer from the context only. If the context does not say, reply that you don't know.",
    messages=[{"role": "user", "content": f"Context:\n{out}\n\nQuestion: {QUESTION}"}],
)

if response.stop_reason == "refusal":
    print("The request was declined.")
else:
    print("".join(b.text for b in response.content if b.type == "text"))
print(f"\n(context: {out.full_tokens} -> {out.kept_tokens} tokens)")
