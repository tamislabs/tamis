"""TamisPostprocessor end to end with a stand-in scorer (no model download)."""
import numpy as np
from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode

from llama_index.postprocessor.tamis import TamisPostprocessor
from tamis import Tamis

DOCS = [
    ("Weather", "It rained in Lisbon on the day of the concert. Many fans waited outside for hours."),
    ("Harbour Lights Live", "Owls performed a four-song encore featuring singles from their first two studio albums, "
     "closing the night with \"Lanterns\". The concert was streamed worldwide. Tickets sold out in minutes."),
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


def nodes():
    return [NodeWithScore(node=TextNode(text=t, metadata={"title": title}, id_=str(k)), score=1.0 - k / 10)
            for k, (title, t) in enumerate(DOCS)]


def run(**kw):
    t = Tamis(_encoder=Overlap(), tokenizer=lambda s: len(s.split()), min_input_tokens=0)
    return TamisPostprocessor(tamis=t, ratio=2, **kw).postprocess_nodes(nodes(), query_bundle=QueryBundle(QUERY))


def test_keeps_the_answer_verbatim():
    out = run()
    text = " ".join(n.node.get_content() for n in out)
    assert "encore" in text and len(text.split()) < len(" ".join(t for _, t in DOCS).split())
    for n in out:
        original = DOCS[int(n.node.id_)][1]
        for s, e in n.node.metadata["tamis_spans"]:
            assert original[s:e] in n.node.get_content()
        assert not n.node.get_content().startswith(DOCS[int(n.node.id_)][0] + ":")  # title not repeated
        assert "tamis_spans" in n.node.excluded_llm_metadata_keys


def test_scores_and_order_kept():
    out = run(keep_empty=True)
    assert [n.node.id_ for n in out] == ["0", "1"]
    assert [n.score for n in out] == [1.0, 0.9]


def test_no_query_returns_nodes_unchanged():
    t = Tamis(_encoder=Overlap(), tokenizer=lambda s: len(s.split()), min_input_tokens=0)
    ns = nodes()
    assert TamisPostprocessor(tamis=t).postprocess_nodes(ns) == ns


def test_misspelt_option_raises_and_settings_round_trip():
    pp = TamisPostprocessor(ratio=4, use_titles=False)
    again = TamisPostprocessor.from_dict(pp.to_dict())
    assert again.ratio == 4 and again.use_titles is False
    try:
        TamisPostprocessor(ratoi=4)
    except Exception as e:
        assert "ratoi" in str(e)
    else:
        raise AssertionError("a misspelt option was silently ignored")
