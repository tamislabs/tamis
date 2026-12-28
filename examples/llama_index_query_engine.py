"""Compress retrieved nodes in a LlamaIndex query engine.

    pip install "tamis[llama-index]"
    python examples/llama_index_query_engine.py

It uses LlamaIndex's default embedding model and LLM (OpenAI, so it needs OPENAI_API_KEY); set
`Settings.embed_model` and `Settings.llm` to use others.
"""
from llama_index.core import Document, VectorStoreIndex
from sample_docs import DOCS, QUESTION

from tamis.integrations.llama_index import TamisPostprocessor

index = VectorStoreIndex.from_documents([Document(text=d["text"], metadata={"title": d["title"]}) for d in DOCS])
engine = index.as_query_engine(similarity_top_k=8, node_postprocessors=[TamisPostprocessor(ratio=5)])

response = engine.query(QUESTION)
print(response)
for node in response.source_nodes:            # what the LLM actually read
    print(f"- {node.node.get_content()!r}")
