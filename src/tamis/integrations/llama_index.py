"""LlamaIndex: a node postprocessor to put after any retriever.

    from tamis.integrations.llama_index import TamisPostprocessor

    query_engine = index.as_query_engine(similarity_top_k=10, node_postprocessors=[TamisPostprocessor(ratio=10)])
    response = query_engine.query("What is the refund window for annual plans?")

The retrieved nodes are read together with the query and compressed under one shared budget, in retrieval order.
Nodes with nothing kept are dropped. Each kept node is a copy with the kept text, its metadata plus 'tamis_spans'
((start, end) ranges of the original text), 'tamis_skipped' and 'tamis_relevance' (the node's relevance to the
query, 0 to 1; all three hidden from the LLM and the embedder), and the same score. With min_relevance (e.g. 0.5), no
nodes come back when nothing retrieved is relevant to the query. A metadata 'title' helps selection; it is not repeated in the kept text, since LlamaIndex shows metadata to
the LLM anyway (use_titles=False to ignore titles).
"""
import copy
from typing import Any, List, Optional

from llama_index.core.bridge.pydantic import ConfigDict, Field, PrivateAttr
from llama_index.core.postprocessor.types import BaseNodePostprocessor
from llama_index.core.schema import MetadataMode, NodeWithScore, QueryBundle

from ..core import MIN_INPUT_TOKENS, Tamis


class TamisPostprocessor(BaseNodePostprocessor):
    ratio: float = Field(default=10.0, description="keep about 1/ratio of the tokens")
    target_tokens: Optional[int] = Field(default=None, description="one token budget for all nodes together")
    model: Optional[str] = Field(default=None, description="Hugging Face id or local folder")
    device: Optional[str] = Field(default=None)
    tokenizer: Any = Field(default=None, description="count tokens like your LLM: a name, a tokenizer or a function")
    use_titles: bool = Field(default=True)
    keep_empty: bool = Field(default=False)
    min_input_tokens: int = Field(default=MIN_INPUT_TOKENS, description="inputs this small come back unchanged")
    min_relevance: Optional[float] = Field(default=None, description="no nodes when nothing is relevant (e.g. 0.5)")
    model_config = ConfigDict(extra="forbid")  # a misspelt option raises instead of being ignored
    _t: Any = PrivateAttr(default=None)

    def __init__(self, tamis: Optional[Tamis] = None, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._t = tamis

    @classmethod
    def class_name(cls) -> str:
        return "TamisPostprocessor"

    def _get(self) -> Tamis:
        if self._t is None:
            self._t = Tamis(self.model, device=self.device, tokenizer=self.tokenizer,
                            min_input_tokens=self.min_input_tokens, min_relevance=self.min_relevance)
        return self._t

    def _postprocess_nodes(self, nodes: List[NodeWithScore],
                           query_bundle: Optional[QueryBundle] = None) -> List[NodeWithScore]:
        if not nodes or query_bundle is None:
            return nodes
        texts = [n.node.get_content(metadata_mode=MetadataMode.NONE) for n in nodes]
        inputs = [{"text": t, "title": (n.node.metadata or {}).get("title") if self.use_titles else None}
                  for t, n in zip(texts, nodes)]
        res = self._get().compress(query_bundle.query_str, inputs, ratio=self.ratio, target_tokens=self.target_tokens)
        out = []
        for i, (n, kept) in enumerate(zip(nodes, res.passages)):
            if not kept and not self.keep_empty:
                continue
            title = inputs[i]["title"]
            if title and kept.startswith(title + ":"):  # LlamaIndex already shows metadata (the title) to the LLM
                kept = kept[len(title) + 1:].lstrip()
                if not kept and not self.keep_empty:  # only the title was kept
                    continue
            node = copy.deepcopy(n.node)
            node.set_content(kept)
            node.metadata = dict(node.metadata or {}, tamis_spans=[(s, e) for j, s, e in res.spans if j == i and s >= 0],
                                 tamis_skipped=res.skipped,
                                 tamis_relevance=res.passage_relevance[i] if res.passage_relevance else None)
            hidden = ["tamis_spans", "tamis_skipped", "tamis_relevance"]
            node.excluded_llm_metadata_keys = list(node.excluded_llm_metadata_keys or []) + hidden
            node.excluded_embed_metadata_keys = list(node.excluded_embed_metadata_keys or []) + hidden
            out.append(NodeWithScore(node=node, score=n.score))
        return out
