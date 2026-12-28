"""Compress retrieved passages with Tamis, then ask an OpenAI model. Budgets are counted in your model's tokens.

    pip install tamis openai tiktoken
    OPENAI_MODEL=<model id> python examples/openai_chat.py
"""
import os

from openai import OpenAI
from sample_docs import DOCS, QUESTION

from tamis import Tamis

tamis = Tamis(tokenizer="gpt-4o")   # count tokens with OpenAI's o200k encoding (needs tiktoken)
client = OpenAI()                   # reads OPENAI_API_KEY

out = tamis.compress(QUESTION, DOCS, target_tokens=150)

response = client.chat.completions.create(
    model=os.environ["OPENAI_MODEL"],
    messages=[
        {"role": "system", "content": "Answer from the context only. If the context does not say, reply that you don't know."},
        {"role": "user", "content": f"Context:\n{out}\n\nQuestion: {QUESTION}"},
    ],
)
print(response.choices[0].message.content)
print(f"\n(context: {out.full_tokens} -> {out.kept_tokens} tokens, saved {out.saved_tokens})")
