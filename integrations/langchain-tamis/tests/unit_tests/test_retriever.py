"""TamisRetriever end to end with a stand-in scorer (no model download)."""
import numpy as np
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever

from langchain_tamis import TamisCompressor, TamisRetriever
from tamis import Tamis

DOCS = [
    "Weather: It rained in Lisbon on the day of the concert. Many fans waited outside for hours.",
    "Harbour Lights Live: Owls performed a four-song encore featuring singles from their first two studio albums, "
    "closing the night with \"Lanterns\". The concert was streamed worldwide. Tickets sold out in minutes.",
]
QUERY = "Which song closed the four-song encore?"


class Overlap:
    """Scores each word by whether the query contains it."""

    def scores(self, question, items):
        q = {w.strip("?.,\"").lower() for w in question.split()}
        out = []
        for it in items:
            sc = np.zeros(len(it))
            pos = 0
            for w in it.split():
                pos = it.index(w, pos)
                sc[pos:pos + len(w)] = 1.0 if w.strip("?.,\"").lower() in q else 0.0
                pos += len(w)
            out.append(sc)
        return out


class Fixed(BaseRetriever):
    docs: list

    def _get_relevant_documents(self, query, *, run_manager):
        return self.docs


def test_retriever_keeps_the_answer():
    t = Tamis(_encoder=Overlap(), tokenizer=lambda s: len(s.split()), min_input_tokens=0)
    r = TamisRetriever(base_retriever=Fixed(docs=[Document(page_content=d, id=str(k)) for k, d in enumerate(DOCS)]),
                       compressor=TamisCompressor(ratio=2, tamis=t))
    out = r.invoke(QUERY)
    text = " ".join(d.page_content for d in out)
    assert "encore" in text and len(text.split()) < len(" ".join(DOCS).split())
    for d in out:
        for s, e in d.metadata["tamis_spans"]:
            assert DOCS[int(d.id)][s:e] in d.page_content


def test_retriever_shares_a_loaded_model_and_rejects_unknown_options():
    t = Tamis(_encoder=Overlap(), tokenizer=lambda s: len(s.split()), min_input_tokens=0)
    base = Fixed(docs=[Document(page_content=d, metadata={"title": "Gig"}) for d in DOCS])
    r = TamisRetriever(base_retriever=base, tamis=t, ratio=3, use_titles=False)
    out = r.invoke(QUERY)  # no model folder is set: this only works if tamis= is used
    assert out and "four-song encore" in " ".join(d.page_content for d in out)  # the stand-in keeps query words
    assert not any(d.page_content.startswith("Gig") for d in out)  # use_titles=False reached the compressor
    try:
        TamisRetriever(base_retriever=base, tamis=t, ratoi=3)
    except Exception as e:
        assert "ratoi" in str(e)
    else:
        raise AssertionError("a misspelt option was silently ignored")
