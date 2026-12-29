"""LangChain: compress what any retriever returns, for the query it was asked.

    from tamis.integrations.langchain import TamisRetriever

    retriever = TamisRetriever(base_retriever=vector_store.as_retriever(search_kwargs={"k": 10}), ratio=10)
    docs = retriever.invoke("What is the refund window for annual plans?")

Or, as a document compressor (with langchain-classic's ContextualCompressionRetriever, or on its own):

    from tamis.integrations.langchain import TamisCompressor
    docs = TamisCompressor(ratio=10).compress_documents(docs, "What is the refund window for annual plans?")

The retrieved documents are read together with the query and compressed under one shared budget, in retrieval order.
Documents with nothing kept are dropped. Each kept document keeps its metadata and id, plus 'tamis_spans' (the
(start, end) character ranges of its original page_content that the kept text quotes) and 'tamis_skipped' (None, or
why the input came back unchanged) and 'tamis_relevance' (the document's relevance to the query, 0 to 1). A metadata
'title' is used, and kept in front of the text (use_titles=False to turn that off). With min_relevance (e.g. 0.5),
no documents come back when nothing retrieved is relevant to the query.
"""
from typing import Any, List, Optional, Sequence

from langchain_core.callbacks import AsyncCallbackManagerForRetrieverRun, CallbackManagerForRetrieverRun, Callbacks
from langchain_core.documents import Document
from langchain_core.documents.compressor import BaseDocumentCompressor
from langchain_core.retrievers import BaseRetriever
from langchain_core.runnables.config import run_in_executor
from pydantic import ConfigDict, PrivateAttr

from ..core import MIN_INPUT_TOKENS, Tamis


class TamisCompressor(BaseDocumentCompressor):
    """Keeps what the query needs from a list of documents, verbatim (a LangChain document compressor)."""
    ratio: float = 10.0                  # keep about 1/ratio of the tokens; ignored if target_tokens is set
    target_tokens: Optional[int] = None  # one token budget for all documents together
    model: Optional[str] = None          # Hugging Face id or local folder (default: $TAMIS_MODEL / the published weights)
    device: Optional[str] = None
    tokenizer: Any = None                # count tokens like your LLM: a name ('gpt-4o'), a tokenizer or a function
    use_titles: bool = True
    keep_empty: bool = False             # keep documents with nothing kept (empty page_content) instead of dropping them
    min_input_tokens: int = MIN_INPUT_TOKENS  # inputs this small come back unchanged (default 0: compress everything)
    min_relevance: Optional[float] = None  # no documents when nothing is relevant (0.5 = the model's own point)
    tamis: Optional[Any] = None          # an already loaded tamis.Tamis to share
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    _t: Any = PrivateAttr(default=None)

    def _get(self) -> Tamis:
        if self._t is None:
            # with tamis= the shared instance's own settings apply (model, device, tokenizer, min_input_tokens,
            # min_relevance)
            self._t = self.tamis if self.tamis is not None else Tamis(self.model, device=self.device,
                                                                      tokenizer=self.tokenizer,
                                                                      min_input_tokens=self.min_input_tokens,
                                                                      min_relevance=self.min_relevance)
        return self._t

    def compress_documents(self, documents: Sequence[Document], query: str,
                           callbacks: Optional[Callbacks] = None) -> Sequence[Document]:
        docs = list(documents)
        if not docs:
            return []
        inputs = [{"text": d.page_content, "title": (d.metadata or {}).get("title") if self.use_titles else None}
                  for d in docs]
        res = self._get().compress(query, inputs, ratio=self.ratio, target_tokens=self.target_tokens)
        out = []
        for i, (d, kept) in enumerate(zip(docs, res.passages)):
            if not kept and not self.keep_empty:
                continue
            meta = dict(d.metadata or {})
            meta["tamis_spans"] = [(s, e) for j, s, e in res.spans if j == i and s >= 0]
            meta["tamis_skipped"] = res.skipped
            meta["tamis_relevance"] = res.passage_relevance[i] if res.passage_relevance else None
            out.append(Document(page_content=kept, metadata=meta, id=getattr(d, "id", None)))
        return out


class TamisRetriever(BaseRetriever):
    """Wraps any retriever: retrieves, then keeps what the query needs (needs only langchain-core).

    base_retriever: the retriever to wrap (retrieve generously, e.g. k=10: Tamis does the cutting)
    compressor:     a TamisCompressor (default: TamisCompressor(ratio=ratio, ...) from the fields below)
    Unknown options raise an error instead of being ignored.
    """
    base_retriever: BaseRetriever
    compressor: Optional[TamisCompressor] = None
    ratio: float = 10.0
    target_tokens: Optional[int] = None
    model: Optional[str] = None
    device: Optional[str] = None
    tokenizer: Any = None
    use_titles: bool = True
    keep_empty: bool = False
    min_input_tokens: int = MIN_INPUT_TOKENS
    min_relevance: Optional[float] = None
    tamis: Optional[Any] = None          # an already loaded tamis.Tamis to share
    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")

    def _comp(self) -> TamisCompressor:
        if self.compressor is None:
            self.compressor = TamisCompressor(ratio=self.ratio, target_tokens=self.target_tokens, model=self.model,
                                              device=self.device, tokenizer=self.tokenizer, use_titles=self.use_titles,
                                              keep_empty=self.keep_empty, min_input_tokens=self.min_input_tokens,
                                              min_relevance=self.min_relevance, tamis=self.tamis)
        return self.compressor

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> List[Document]:
        docs = self.base_retriever.invoke(query, config={"callbacks": run_manager.get_child()})
        return list(self._comp().compress_documents(docs, query))

    async def _aget_relevant_documents(self, query: str, *,
                                       run_manager: AsyncCallbackManagerForRetrieverRun) -> List[Document]:
        docs = await self.base_retriever.ainvoke(query, config={"callbacks": run_manager.get_child()})
        return list(await run_in_executor(None, self._comp().compress_documents, docs, query))
