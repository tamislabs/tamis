"""Wrap any LangChain retriever so it returns compressed documents.

    pip install "tamis[langchain]" langchain-community
    python examples/langchain_retriever.py
"""
from langchain_community.retrievers import BM25Retriever   # any retriever works; BM25 needs no API key
from langchain_core.documents import Document
from sample_docs import DOCS, QUESTION

from tamis.integrations.langchain import TamisRetriever

docs = [Document(page_content=d["text"], metadata={"title": d["title"]}) for d in DOCS]
base = BM25Retriever.from_documents(docs, k=8)

retriever = TamisRetriever(base_retriever=base, ratio=5)
for doc in retriever.invoke(QUESTION):        # documents with nothing kept are dropped
    print(f"[{doc.metadata['title']}] {doc.page_content}")
