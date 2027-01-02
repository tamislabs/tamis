"""Tests that need no model: selection, rendering, budgets, inputs, spans and the API, with a stand-in encoder."""
import json
import re
from types import SimpleNamespace

import numpy as np

import pytest

from tamis import CompressResult, Tamis, token_counter
from tamis._inputs import Layout, chunk_ranges
from tamis._select import compress_scored, count_blocks
from tamis._text import STOP, item_sentences

CONTENT = re.compile(r"[^\W_](?:[^\W_]|['-])*")


def content_words(text):
    """Lower-cased content words with a crude suffix strip: the lexical stand-in encoders below score by overlap."""
    out = set()
    for w in CONTENT.findall(text):
        w = w.lower()
        if w in STOP or len(w) < 2:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if len(w) > len(suf) + 2 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.add(w)
    return out

WORDS = lambda s: len(s.split())  # noqa: E731  a simple token counter for tests

P1 = ("Velvet Owls: Harbour Lights Live: Owls performed a four-song encore featuring singles from their first two "
      "studio albums, closing the night with \"Lanterns\". The concert was streamed worldwide. Tickets sold out in minutes.")
P2 = ("Lanterns (song): \"Lanterns\" is a song by the band Velvet Owls. It was released in 2017 as a promotional single. "
      "The song was written by the band and several collaborators.")
P3 = "Weather: It rained in Lisbon on the day of the concert. Many fans waited outside for hours."
Q = "Which song closed the four-song encore?"


class FakeEncoder:
    """Scores a sentence by how many question words it shares (a stand-in for the model)."""
    calls = 0

    def scores(self, question, items):
        FakeEncoder.calls += 1
        q = content_words(question)
        out = []
        for it in items:
            sc = np.zeros(len(it))
            for _, s, e in item_sentences(it):
                sc[s:e] = len(content_words(it[s:e]) & q)
            out.append(sc.astype(np.float16))
        return out


class Broken:
    def scores(self, question, items):
        raise RuntimeError("boom")


def tamis(**kw):
    return Tamis(_encoder=kw.pop("_encoder", FakeEncoder()), tokenizer=WORDS,
                 min_input_tokens=kw.pop("min_input_tokens", 0), **kw)


def pieces(block):
    return [p for p in block.split(" … ") if p.strip()]


def check_spans(out, texts):
    """Every span is a verbatim range of the caller's text and appears in that passage's kept text; spans of one
    passage never overlap, so kept and left-out ranges rebuild it exactly (README: "What was left out")."""
    for p, s, e in out.spans:
        if s >= 0:
            assert texts[p][s:e] in out.passages[p], (p, texts[p][s:e])
    for p, text in enumerate(texts):
        mine = sorted((s, e) for q, s, e in out.spans if q == p and s >= 0)
        assert all(a[1] <= b[0] for a, b in zip(mine, mine[1:])), (p, mine)
        assert all(0 <= s < e <= len(text) for s, e in mine), (p, mine)


# ---------------------------------------------------------------- selection core

def test_kept_text_is_verbatim():
    items = [P1, P2, P3]
    kept, spans = compress_scored(items, FakeEncoder().scores(Q, items), 20, WORDS)
    assert any(kept)
    for item, block in zip(items, kept):
        for p in pieces(block):
            assert p in item or p.startswith(item.split(": ", 1)[0] + ":"), p
    for i, s, e in spans:
        assert items[i][s:e] in kept[i]


def test_budget_is_respected():
    items = [P1, P2, P3]
    scores = FakeEncoder().scores(Q, items)
    for budget in (8, 15, 30, 60):
        kept, _ = compress_scored(items, scores, budget, WORDS)
        assert count_blocks(kept, WORDS) <= budget


def test_title_is_put_in_front():
    kept, _ = compress_scored([P1], FakeEncoder().scores(Q, [P1]), 15, WORDS)
    assert kept[0].startswith("Velvet Owls: Harbour Lights Live:")


def test_relevant_passage_wins():
    items = [P3, P1]
    kept, _ = compress_scored(items, FakeEncoder().scores(Q, items), 12, WORDS)
    assert "encore" in kept[1]  # the stand-in scores whole sentences, so which words of it fit is not tested here
    assert "rained" not in kept[0]


# ---------------------------------------------------------------- API

def test_api_basics():
    out = tamis().compress(Q, [P1, P2, P3], ratio=4)
    assert isinstance(out, CompressResult) and out.skipped is None
    assert len(out.passages) == 3
    assert out.kept_tokens <= out.budget == int(out.full_tokens / 4)
    assert out.ratio >= 4 and out.saved_tokens == out.full_tokens - out.kept_tokens
    assert out.text == "\n\n".join(p.strip() for p in out.passages if p.strip())
    assert str(out) == out.text and f"{out}" == out.text
    assert set(out.to_dict()) >= {"text", "passages", "spans", "ratio", "skipped"}
    check_spans(out, [P1, P2, P3])


def test_api_inputs():
    t = tamis()
    with pytest.raises(ValueError):
        t.compress("", [P1])
    with pytest.raises(ValueError):
        t.compress("Which song?", ["  "])
    with pytest.raises(ValueError):
        t.compress("Which song?", [P1], ratio=0.5)


def test_unchanged_cases():
    fits = tamis().compress(Q, P1, target_tokens=10_000)  # a string is one passage
    assert fits.skipped == "fits" and fits.passages == [P1] and fits.kept_tokens == fits.full_tokens
    n = FakeEncoder.calls
    short = tamis(min_input_tokens=300).compress(Q, [P1, P2])
    assert short.skipped == "short" and short.passages == [P1, P2] and FakeEncoder.calls == n  # no model call
    broken = tamis(_encoder=Broken()).compress(Q, [P1, P2, P3], ratio=4)
    assert broken.skipped.startswith("error: RuntimeError") and broken.passages == [P1, P2, P3]
    with pytest.raises(RuntimeError):
        tamis(_encoder=Broken(), fail_open=False).compress(Q, [P1, P2, P3], ratio=4)



def test_compress_function_settings():
    """compress() takes min_input_tokens and fail_open like Tamis, without changing the cached model's settings."""
    import tamis.core as core
    core._LOADED[("stand-in", None, None)] = tamis()
    core._LOADED[("broken", None, None)] = tamis(_encoder=Broken())
    try:
        core._LOADED[("stand-in", None, None)].min_input_tokens = 50  # compress() uses its own argument instead
        out = core.compress(Q, [P1, P2, P3], ratio=4, model="stand-in")  # default minimum 0: always compressed
        assert out.skipped is None and out.kept_tokens < out.full_tokens
        short = core.compress(Q, [P1, P2, P3], ratio=4, model="stand-in", min_input_tokens=10_000)
        assert short.skipped == "short" and short.kept_tokens > short.budget  # a skipped input comes back whole
        assert core._LOADED[("stand-in", None, None)].min_input_tokens == 50  # the cached instance is unchanged
        broken = core.compress(Q, [P1, P2, P3], ratio=4, model="broken", min_input_tokens=0)
        assert broken.skipped.startswith("error: RuntimeError")
        with pytest.raises(RuntimeError):
            core.compress(Q, [P1, P2, P3], ratio=4, model="broken", min_input_tokens=0, fail_open=False)
        with pytest.raises(TypeError):
            Tamis(encoder=FakeEncoder())  # the scorer hook is private (_encoder)
    finally:
        core._LOADED.pop(("stand-in", None, None), None)
        core._LOADED.pop(("broken", None, None), None)

def test_dicts_and_documents():
    class LC:  # LangChain-like
        def __init__(self, text, title=None):
            self.page_content, self.metadata = text, ({"title": title} if title else {})

    class LINode:  # LlamaIndex-like
        def __init__(self, text):
            self.text, self.metadata = text, {}

        def get_content(self, metadata_mode=None):
            return self.text

    class LIScored:
        def __init__(self, node):
            self.node, self.score = node, 0.5

    class HS:  # Haystack-like
        def __init__(self, text):
            self.content, self.meta = text, {}

    body = P1.split(": ", 2)[2]
    lay = Layout([{"title": "Harbour Lights Live", "text": body}, LC(P2), LIScored(LINode(P3)), HS(P3), "plain"])
    assert lay.items[0] == "Harbour Lights Live: " + body
    assert lay.items[1:] == [P2, P3, P3, "plain"]
    out = tamis().compress(Q, [{"title": "Harbour Lights Live", "text": body}, LC(P2), LIScored(LINode(P3))], ratio=3)
    assert out.passages[0].startswith("Harbour Lights Live:")
    check_spans(out, [body, P2, P3])


def long_doc(n_par=12):
    pars = []
    for k in range(n_par):
        pars.append(" ".join(f"Paragraph {k} sentence {j} talks about gardening and soil and weather." for j in range(6)))
    pars[7] += " The four-song encore closed with the song Lanterns, a fan favourite."
    return "\n\n".join(pars)


def test_long_document_is_chunked_and_mapped_back():
    doc = long_doc()
    assert len(doc.split()) > 400
    ranges = chunk_ranges(doc)
    assert len(ranges) > 1 and all(len(doc[a:b].split()) <= 250 + 60 for a, b in ranges)
    assert all(doc[a:b].strip() == doc[a:b] for a, b in ranges)
    assert all(not doc[b:a2].strip() for (_, b), (a2, _) in zip(ranges, ranges[1:]))  # nothing lost between chunks
    lay = Layout([{"title": "Garden notes", "text": doc}])
    assert len(lay.items) == len(ranges) and all(x.startswith("Garden notes: ") for x in lay.items)
    out = tamis().compress(Q, [{"title": "Garden notes", "text": doc}], target_tokens=40)
    assert len(out.passages) == 1 and "Lanterns" in out.passages[0]
    assert out.passages[0].startswith("Garden notes:") and out.passages[0].count("Garden notes:") == 1
    assert out.kept_tokens <= 40
    check_spans(out, [doc])
    assert out.meta["chunks"] == len(ranges)
    wide = tamis().compress(Q, [{"title": "Garden notes", "text": doc}], ratio=2)  # several chunks kept, one title
    assert wide.passages[0].count("Garden notes:") == 1 and wide.kept_tokens <= wide.budget
    check_spans(wide, [doc])


def test_short_passages_are_not_chunked():
    # eval passages ('Title: text' of up to ~310 words) must be read whole, as evaluated
    p = "Title: " + " ".join(["word"] * 390)
    assert Layout([p]).items == [p]


def test_token_counter_kinds():
    class HFLike:
        def encode(self, s, add_special_tokens=True):
            return s.split() + (["<s>"] if add_special_tokens else [])

    class TikLike:
        eot_token = 0

        def encode(self, s, disallowed_special="all"):
            assert disallowed_special == ()
            return s.split()

    assert token_counter(WORDS)("a b c") == 3
    assert token_counter(HFLike())("a b c") == 3
    assert token_counter(TikLike())("a b <|endoftext|>") == 3


# ---------------------------------------------------------------- integrations

def test_langchain_compressor():
    pytest.importorskip("langchain_core")
    from langchain_core.documents import Document
    from tamis.integrations.langchain import TamisCompressor
    body = P1.split(": ", 2)[2]
    docs = [Document(page_content=P3, metadata={"src": "a"}, id="d3"),
            Document(page_content=body, metadata={"title": "Harbour Lights Live", "src": "b"}, id="d1")]
    out = TamisCompressor(ratio=3, tamis=tamis()).compress_documents(docs, Q)
    assert out and all(d.metadata["tamis_skipped"] is None for d in out)
    kept = {d.id: d for d in out}
    assert "d1" in kept and "encore" in kept["d1"].page_content and kept["d1"].metadata["src"] == "b"
    assert kept["d1"].page_content.startswith("Harbour Lights Live:")
    for s, e in kept["d1"].metadata["tamis_spans"]:
        assert body[s:e] in kept["d1"].page_content
    assert docs[1].page_content == body  # originals untouched


def test_langchain_retriever():
    pytest.importorskip("langchain_core")
    import asyncio
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
    from tamis.integrations.langchain import TamisCompressor, TamisRetriever

    class Fixed(BaseRetriever):
        docs: list

        def _get_relevant_documents(self, query, *, run_manager):
            return self.docs

    base = Fixed(docs=[Document(page_content=P3), Document(page_content=P1), Document(page_content=P2)])
    r = TamisRetriever(base_retriever=base, compressor=TamisCompressor(ratio=3, tamis=tamis()))
    out = r.invoke(Q)
    assert out and any("encore" in d.page_content for d in out) and len(out) <= 3
    assert [d.page_content for d in asyncio.run(r.ainvoke(Q))] == [d.page_content for d in out]


def test_llama_index_postprocessor():
    pytest.importorskip("llama_index.core")
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    from tamis.integrations.llama_index import TamisPostprocessor
    body = P1.split(": ", 2)[2]
    nodes = [NodeWithScore(node=TextNode(text=P3), score=0.9),
             NodeWithScore(node=TextNode(text=body, metadata={"title": "Harbour Lights Live"}), score=0.8)]
    out = TamisPostprocessor(tamis=tamis(), ratio=3).postprocess_nodes(nodes, query_bundle=QueryBundle(Q))
    assert out and any("encore" in n.node.get_content() for n in out)
    for n in out:
        assert not n.node.get_content().startswith("Harbour Lights Live:")  # the title is shown as metadata, not twice
        assert "tamis_spans" in n.node.excluded_llm_metadata_keys
    assert nodes[1].node.get_content() == body  # originals untouched



def _recording_tamis(seen):
    """Stands in for the Tamis class inside an adapter or the CLI: records min_input_tokens, loads no model."""
    def make(model=None, device=None, tokenizer=None, min_input_tokens=0, **kw):
        seen.append(min_input_tokens)
        return tamis(min_input_tokens=min_input_tokens)
    return make


def test_min_input_tokens_default_is_zero_everywhere():
    import inspect
    import tamis.core as core
    assert core.MIN_INPUT_TOKENS == 0
    assert inspect.signature(Tamis).parameters["min_input_tokens"].default == 0
    assert inspect.signature(core.compress).parameters["min_input_tokens"].default == 0


def test_cli_min_input_tokens(monkeypatch, tmp_path, capsys):
    import tamis.core as core
    from tamis import cli
    seen = []
    monkeypatch.setattr(core, "Tamis", _recording_tamis(seen))
    f = tmp_path / "p.txt"
    f.write_text(P1 + "\n\n" + P2 + "\n\n" + P3)
    assert cli.main(["-q", Q, "-r", "4", str(f)]) == 0
    assert seen[-1] == 0 and len(capsys.readouterr().out.split()) < len((P1 + P2 + P3).split())
    assert cli.main(["-q", Q, "-r", "4", "--min-input-tokens", "10000", "--json", str(f)]) == 0
    assert seen[-1] == 10_000 and json.loads(capsys.readouterr().out)["skipped"] == "short"


def test_adapters_min_input_tokens(monkeypatch):
    pytest.importorskip("langchain_core")
    from langchain_core.documents import Document
    import tamis.integrations.langchain as lc
    seen = []
    monkeypatch.setattr(lc, "Tamis", _recording_tamis(seen))
    docs = [Document(page_content=P1), Document(page_content=P2), Document(page_content=P3)]
    out = lc.TamisCompressor(ratio=3, min_input_tokens=10_000).compress_documents(docs, Q)
    assert seen[-1] == 10_000 and [d.metadata["tamis_skipped"] for d in out] == ["short"] * 3
    lc.TamisCompressor(ratio=3).compress_documents(docs, Q)
    assert seen[-1] == 0

    class Fixed(lc.BaseRetriever):
        docs: list

        def _get_relevant_documents(self, query, *, run_manager):
            return self.docs

    lc.TamisRetriever(base_retriever=Fixed(docs=docs), ratio=3, min_input_tokens=777).invoke(Q)
    assert seen[-1] == 777


def test_llama_index_min_input_tokens(monkeypatch):
    pytest.importorskip("llama_index.core")
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    import tamis.integrations.llama_index as li
    seen = []
    monkeypatch.setattr(li, "Tamis", _recording_tamis(seen))
    nodes = [NodeWithScore(node=TextNode(text=t), score=1.0) for t in (P1, P2, P3)]
    out = li.TamisPostprocessor(ratio=3, min_input_tokens=10_000).postprocess_nodes(nodes, query_bundle=QueryBundle(Q))
    assert seen[-1] == 10_000 and [n.node.metadata["tamis_skipped"] for n in out] == ["short"] * 3
    li.TamisPostprocessor(ratio=3).postprocess_nodes(nodes, query_bundle=QueryBundle(Q))
    assert seen[-1] == 0

# ---------------------------------------------------------------- tool outputs (line units)

TOOL_OUT = "\n".join([
    "============================= test session starts ==============================",
    "collected 3 items",
    "",
    "tests/test_parse.py::test_dates PASSED",
    "tests/test_parse.py::test_amounts FAILED",
    "    def test_amounts():",
    ">       assert parse_amount('1,200.50') == 1200.5",
    "E       ValueError: could not convert string to float: '1,200.50'",
    "tests/test_parse.py::test_names PASSED",
    "========================= 1 failed, 2 passed in 0.12s ==========================",
])


def test_inline_code_is_never_cut():
    from tamis._select import prepare, render
    item = "Fix: call `parse_amount(text, strict=True)` before saving the invoice. Then `retry` it."
    recs = prepare([item], [np.ones(len(item))])
    by_sent = {}
    for r in recs:
        by_sent.setdefault((r["item"], r["sent"]), []).append(r)
    words = [r["w"] for r in by_sent[(0, 0)]]
    # keep only "parse amount" (the first words inside the code span) and "before" (right after it)
    chosen = {(0, 0): [[words.index("parse"), words.index("amount")], [words.index("before"), words.index("before")]]}
    cut, _ = render([item], by_sent, chosen, code=False)
    blocks, spans = render([item], by_sent, chosen)
    assert "`parse_amount(text, strict=True)`" not in cut[0]  # without the rule the span is cut
    assert "`parse_amount(text, strict=True)` before" in blocks[0]  # whole span, and "before" is not repeated
    assert blocks[0].count("parse_amount") == 1 and blocks[0].count("`") % 2 == 0
    check_spans(SimpleNamespace(spans=spans, passages=blocks), [item])
    t = tamis()
    out = t.compress("Which function parses the amount?", [item, P3], target_tokens=6)
    for line in out.text.split("\n"):
        assert line.count("`") % 2 == 0, line  # no open code span in the public output either
    check_spans(out, [item, P3])


def test_tool_output_kept_in_whole_lines():
    t = tamis()
    out = t.compress("Why does parse_amount fail on the amount string?", [{"text": TOOL_OUT, "tool": "bash"}, P3],
                     target_tokens=25)
    kept = out.passages[0]
    assert kept and not kept.startswith("[Tool output")  # the header the model read is not returned
    lines = TOOL_OUT.split("\n")
    for x in kept.split("\n"):
        assert x == "…" or x in lines, x  # whole lines, verbatim, indentation included
    assert any("ValueError" in x for x in kept.split("\n"))
    check_spans(out, [TOOL_OUT, P3])
    for p, s, e in out.spans:
        if p == 0:
            assert TOOL_OUT[s:e] in lines  # every span is one whole line


def test_tool_output_is_not_chunked_and_sentences_unchanged():
    long_out = "\n".join(f"line {k}: value {k * 7} ok" for k in range(600))  # far over the chunking size
    lay = Layout([{"text": long_out, "tool": "grep"}, P1])
    assert len(lay.items) == 2 and lay.items[0].startswith("[Tool output: grep]\n")
    assert lay.originals()[0] == long_out
    assert [u[1:] for u in item_sentences(lay.items[0])][1][0] == len("[Tool output: grep]\n")
    assert item_sentences(P1) == item_sentences(Layout([P1]).items[0])  # ordinary passages: sentence units as before


def test_revision_is_pinned_for_the_default_model(monkeypatch):
    import tamis._model
    import tamis.core as core
    seen = []

    class Recorder(FakeEncoder):
        def __init__(self, path, device=None, revision=None):
            seen.append((path, revision))

    monkeypatch.setattr(tamis._model, "Encoder", Recorder)
    monkeypatch.delenv("TAMIS_MODEL", raising=False)
    monkeypatch.setattr(core, "DEFAULT_MODEL", "org/model")
    monkeypatch.setattr(core, "DEFAULT_REVISION", "abc123")
    monkeypatch.setattr(core, "_LOADED", {})
    Tamis()
    Tamis("org/model")
    Tamis(revision="v2")
    Tamis("other/model")
    Tamis("other/model", revision="def456")
    monkeypatch.setenv("TAMIS_MODEL", "/some/folder")
    Tamis()
    core.compress(Q, [P1, P2], model="org/model", tokenizer=WORDS)
    assert seen == [("org/model", "abc123"), ("org/model", "abc123"), ("org/model", "v2"), ("other/model", None),
                    ("other/model", "def456"), ("/some/folder", None), ("org/model", "abc123")]
    assert core.resolve_model("org/model", "") == ("org/model", "abc123")
    monkeypatch.setattr(core, "DEFAULT_REVISION", "")
    assert core.resolve_model("org/model") == ("org/model", None)  # nothing pinned yet: the latest commit


def test_published_default_model_has_a_pinned_commit():
    import re
    import tamis.core as core
    if core.DEFAULT_MODEL:  # set at upload: the release must pin the exact commit it was tested with
        assert re.fullmatch(r"[0-9a-f]{40}", core.DEFAULT_REVISION), "set DEFAULT_REVISION to the full commit hash"


def test_version_matches_pyproject():
    import os
    import re
    import tamis
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "pyproject.toml")
    if not os.path.exists(path):  # tests run from an installed wheel
        pytest.skip("no pyproject.toml next to the tests")
    version = re.search(r'^version = "([^"]+)"', open(path).read(), re.M).group(1)
    assert tamis.__version__ == version


# ---------------------------------------------------------------- relevance ("nothing here is relevant")

class ChannelEncoder:
    """Raw channels like the model's: a sentence's logit is 4 per shared question word minus 2, so a sentence sharing
    no question word sits under the null point (logit 0)."""

    def channels(self, question, items):
        q = content_words(question)
        sent = []
        for it in items:
            sc = np.full(len(it), np.nan)
            for _, s, e in item_sentences(it):
                sc[s:e] = 4.0 * len(content_words(it[s:e]) & q) - 2.0
            sent.append(sc.astype(np.float16))
        return sent, [x.copy() for x in sent]


class ScoresOnly:
    """The same encoder seen only through scores(): what selection used before relevance existed."""

    def scores(self, question, items):
        from tamis._model import zmix
        return zmix(*ChannelEncoder().channels(question, items))


def sig(v):
    return 1 / (1 + np.exp(-v))


def test_relevance_is_reported_and_selection_is_unchanged():
    out = tamis(_encoder=ChannelEncoder()).compress(Q, [P1, P2, P3], ratio=4)
    ref = tamis(_encoder=ScoresOnly()).compress(Q, [P1, P2, P3], ratio=4)
    assert out.text == ref.text and out.spans == ref.spans  # the channels path selects exactly as before
    assert ref.relevance is None and ref.relevant is None and ref.passage_relevance is None
    best = max(4.0 * len(content_words(s) & content_words(Q)) - 2.0
               for p in (P1, P2, P3) for s in [p[a:b] for _, a, b in item_sentences(p)])
    assert out.relevant is True and abs(out.relevance - sig(best)) < 1e-3
    assert len(out.passage_relevance) == 3 and out.passage_relevance[0] > out.passage_relevance[2]
    d = out.to_dict()
    assert d["relevant"] is True and d["relevance"] == round(out.relevance, 4) and len(d["passage_relevance"]) == 3
    json.dumps(d)


def test_min_relevance_returns_nothing_when_nothing_is_relevant():
    q = "What is the boiling point of mercury?"  # shares no word with the passages: every logit is -2
    filled = tamis(_encoder=ChannelEncoder()).compress(q, [P1, P2, P3], ratio=4)
    assert filled.text and filled.relevant is False and abs(filled.relevance - sig(-2.0)) < 1e-3  # default: fills
    out = tamis(_encoder=ChannelEncoder(), min_relevance=0.5).compress(q, [P1, P2, P3], ratio=4)
    assert out.text == "" and str(out) == "" and out.passages == ["", "", ""] and out.spans == []
    assert out.kept_tokens == 0 and out.skipped is None and out.relevant is False
    assert out.full_tokens == filled.full_tokens and out.budget == filled.budget
    kept = tamis(_encoder=ChannelEncoder(), min_relevance=0.5).compress(Q, [P1, P2, P3], ratio=4)
    assert kept.text == tamis(_encoder=ChannelEncoder()).compress(Q, [P1, P2, P3], ratio=4).text


def test_min_relevance_scores_inputs_that_fit_or_are_short():
    q_off = "What is the boiling point of mercury?"
    plain = tamis(_encoder=ChannelEncoder()).compress(Q, [P1, P2, P3], ratio=1)
    assert plain.skipped == "fits" and plain.relevance is None  # not scored without min_relevance
    fits = tamis(_encoder=ChannelEncoder(), min_relevance=0.5).compress(Q, [P1, P2, P3], ratio=1)
    assert fits.skipped == "fits" and fits.relevant is True and fits.text == plain.text
    off = tamis(_encoder=ChannelEncoder(), min_relevance=0.5).compress(q_off, [P1, P2, P3], ratio=1)
    assert off.text == "" and off.relevant is False
    short = tamis(_encoder=ChannelEncoder(), min_relevance=0.5, min_input_tokens=10_000).compress(q_off, [P1, P2], ratio=4)
    assert short.text == "" and short.relevant is False
    short_ok = tamis(_encoder=ChannelEncoder(), min_relevance=0.5, min_input_tokens=10_000).compress(Q, [P1, P2], ratio=4)
    assert short_ok.skipped == "short" and short_ok.relevant is True


def test_relevance_edge_cases():
    out = tamis(_encoder=ChannelEncoder()).compress(Q, [P1, "", P3], ratio=4)
    assert out.passage_relevance[1] is None and out.passage_relevance[0] is not None
    no_channels = tamis(_encoder=FakeEncoder(), min_relevance=0.5).compress(Q, [P1, P2, P3], ratio=4)
    assert no_channels.text and no_channels.relevance is None  # an encoder without raw scores never drops input
    broken = tamis(_encoder=Broken(), min_relevance=0.5).compress(Q, [P1, P2, P3], ratio=4)
    assert broken.skipped.startswith("error") and broken.relevance is None and broken.text
    for bad in (-0.1, 1.5, "0.5"):
        with pytest.raises(ValueError):
            tamis(min_relevance=bad)


def test_compress_function_min_relevance():
    import tamis.core as core
    core._LOADED[("channels", None, None)] = tamis(_encoder=ChannelEncoder())
    try:
        off = core.compress("What is the boiling point of mercury?", [P1, P2, P3], ratio=4, model="channels",
                            min_relevance=0.5)
        assert off.text == "" and off.relevant is False
        assert core._LOADED[("channels", None, None)].min_relevance is None  # the cached instance is unchanged
        on = core.compress(Q, [P1, P2, P3], ratio=4, model="channels")
        assert on.text and on.relevant is True
        with pytest.raises(ValueError):
            core.compress(Q, [P1, P2, P3], model="channels", min_relevance=-1)
    finally:
        core._LOADED.pop(("channels", None, None), None)


def _channel_tamis():
    """Stands in for the Tamis class inside an adapter or the CLI: passes min_relevance on, raw channels, no model."""
    def make(model=None, device=None, tokenizer=None, min_input_tokens=0, min_relevance=None, **kw):
        return tamis(_encoder=ChannelEncoder(), min_input_tokens=min_input_tokens, min_relevance=min_relevance)
    return make


def test_langchain_min_relevance(monkeypatch):
    pytest.importorskip("langchain_core")
    from langchain_core.documents import Document
    import tamis.integrations.langchain as lc
    monkeypatch.setattr(lc, "Tamis", _channel_tamis())
    docs = [Document(page_content=P1), Document(page_content=P2), Document(page_content=P3)]
    off = "What is the boiling point of mercury?"
    assert lc.TamisCompressor(ratio=3, min_relevance=0.5).compress_documents(docs, off) == []  # nothing relevant
    assert lc.TamisCompressor(ratio=3).compress_documents(docs, off)  # default: the budget is filled
    out = lc.TamisCompressor(ratio=3, min_relevance=0.5).compress_documents(docs, Q)
    assert out and all(0 <= d.metadata["tamis_relevance"] <= 1 for d in out)

    class Fixed(lc.BaseRetriever):
        docs: list

        def _get_relevant_documents(self, query, *, run_manager):
            return self.docs

    assert lc.TamisRetriever(base_retriever=Fixed(docs=docs), ratio=3, min_relevance=0.5).invoke(off) == []
    shared = tamis(_encoder=ChannelEncoder(), min_relevance=0.5)  # tamis=: the shared instance's settings apply
    assert lc.TamisCompressor(ratio=3, tamis=shared).compress_documents(docs, off) == []


def test_llama_index_min_relevance(monkeypatch):
    pytest.importorskip("llama_index.core")
    from llama_index.core.schema import NodeWithScore, QueryBundle, TextNode
    import tamis.integrations.llama_index as li
    monkeypatch.setattr(li, "Tamis", _channel_tamis())
    nodes = [NodeWithScore(node=TextNode(text=t), score=1.0) for t in (P1, P2, P3)]
    off = QueryBundle("What is the boiling point of mercury?")
    assert li.TamisPostprocessor(ratio=3, min_relevance=0.5).postprocess_nodes(nodes, query_bundle=off) == []
    out = li.TamisPostprocessor(ratio=3, min_relevance=0.5).postprocess_nodes(nodes, query_bundle=QueryBundle(Q))
    assert out and all("tamis_relevance" in n.node.excluded_llm_metadata_keys for n in out)


def test_cli_min_relevance(monkeypatch, tmp_path, capsys):
    import tamis.cli as cli
    import tamis.core as core
    monkeypatch.setattr(core, "Tamis", _channel_tamis())
    files = []
    for i, p in enumerate((P1, P2, P3)):
        f = tmp_path / f"p{i}.txt"
        f.write_text(p)
        files.append(str(f))
    assert cli.main(["-q", "What is the boiling point of mercury?", "--min-relevance", "0.5", "--json"] + files) == 0
    d = json.loads(capsys.readouterr().out)
    assert d["text"] == "" and d["relevant"] is False and d["kept_tokens"] == 0
    assert cli.main(["-q", Q, "--min-relevance", "0.5", "--stats"] + files) == 0
    io = capsys.readouterr()
    # the stand-in scores whole sentences, so at this budget the first units of the encore sentence are kept
    assert "Harbour Lights Live: Owls performed" in io.out and "relevance" in io.err
