"""Inputs: whatever the caller has, turned into the passages the model was evaluated on, and the output mapped back.

Accepted passages: one string; a list of strings; dicts with 'text' / 'content' / 'page_content' (and an optional
'title'); LangChain Documents; LlamaIndex nodes (or NodeWithScore); Haystack Documents. A title comes from a dict's
'title' or a document's metadata 'title'. A dict with a 'tool' name ({'text': output, 'tool': 'bash'}) is a tool
output: it is read whole (never chunked) under a "[Tool output: <tool>]" header line and kept in whole lines; the
header is not part of the returned text.

The model was evaluated on passages of up to about 250 words written as 'Title: text', so:
- a passage with a title is read as 'Title: text' (the title is kept in front of whatever is kept from it);
- a passage longer than SPLIT_OVER words is read as consecutive chunks of up to CHUNK_WORDS words, cut at paragraph
  ends, else sentence ends, else line breaks, as long documents were in evaluation; each chunk carries the title.
The output is mapped back: one kept text per input passage, and spans as character ranges of the caller's own text.
"""
import re

from ._text import item_sentences

CHUNK_WORDS = 250   # chunk size for long passages (as the evaluation's long documents)
MIN_TAIL = 60       # a shorter last chunk joins the one before it
SPLIT_OVER = 400    # passages up to this many words are read whole
_PARA = re.compile(r"\n[ \t]*\n")
_WS = re.compile(r"\S+")


def _text_of(p):
    """(title, text) of one passage of any accepted kind."""
    if isinstance(p, str):
        return None, p
    if isinstance(p, dict):
        for k in ("text", "content", "page_content"):
            if isinstance(p.get(k), str):
                return _title(p.get("title") or (p.get("metadata") or {}).get("title")), p[k]
        raise TypeError("a passage dict needs a 'text', 'content' or 'page_content' string")
    node = getattr(p, "node", None)  # LlamaIndex NodeWithScore
    if node is not None and hasattr(node, "get_content"):
        p = node
    meta = getattr(p, "metadata", None) or getattr(p, "meta", None) or {}
    title = _title(meta.get("title")) if isinstance(meta, dict) else None
    if isinstance(getattr(p, "page_content", None), str):  # LangChain
        return title, p.page_content
    if hasattr(p, "get_content"):  # LlamaIndex node: the text only, not its metadata
        try:
            return title, p.get_content(metadata_mode="none")
        except TypeError:
            return title, p.get_content()
    if isinstance(getattr(p, "content", None), str):  # Haystack
        return title, p.content
    raise TypeError(f"cannot read a passage of type {type(p).__name__}; pass strings or dicts with 'text'")


def _title(t):
    if not isinstance(t, str):
        return None
    t = " ".join(t.split())
    return t or None


def _as_list(passages):
    if isinstance(passages, (str, dict)) or hasattr(passages, "page_content"):
        return [passages]
    return list(passages)


def _tool_of(p):
    """The tool name of a tool-output passage ({'text': ..., 'tool': 'bash'}), else None."""
    t = p.get("tool") if isinstance(p, dict) else None
    if not isinstance(t, str):
        return None
    return " ".join(t.split()) or None


def normalize(passages):
    """[(title, text)] for the accepted kinds of input."""
    return [_text_of(p) for p in _as_list(passages)]


def _units(text, a, b, maxw):
    """(start, end) pieces of text[a:b] of at most maxw words: sentences, else lines, else runs of words."""
    out = []
    for _, s, e in item_sentences(text[a:b]):
        s, e = a + s, a + e
        if len(text[s:e].split()) <= maxw:
            out.append((s, e))
            continue
        ws = [(m.start() + s, m.end() + s) for m in _WS.finditer(text[s:e])]
        for k in range(0, len(ws), maxw):
            out.append((ws[k][0], ws[min(k + maxw, len(ws)) - 1][1]))
    return out


def chunk_ranges(text, maxw=CHUNK_WORDS, min_tail=MIN_TAIL):
    """(start, end) ranges of text, in order: paragraphs packed up to about maxw words; a longer paragraph is cut at
    sentence ends; a short last chunk joins the previous one."""
    units, start = [], 0
    bounds = [(m.start(), m.end()) for m in _PARA.finditer(text)] + [(len(text), len(text))]
    for bs, be in bounds:
        if text[start:bs].strip():
            n = len(text[start:bs].split())
            units += [(start, bs, n)] if n <= maxw else [(s, e, len(text[s:e].split())) for s, e in
                                                         _units(text, start, bs, maxw)]
        start = be
    chunks, cur, words = [], None, 0
    for s, e, n in units:
        if cur is not None and words + n > maxw and words >= min_tail:
            chunks.append([cur, prev_end, words])
            cur, words = None, 0
        if cur is None:
            cur = s
        words += n
        prev_end = e
    if cur is not None:
        if chunks and words < min_tail and chunks[-1][2] + words <= maxw + min_tail:
            chunks[-1][1], chunks[-1][2] = prev_end, chunks[-1][2] + words
        else:
            chunks.append([cur, prev_end, words])
    return [(s, e) for s, e, _ in chunks]


class Layout:
    """The model's passages ('items') for the caller's passages, and the way back."""

    def __init__(self, passages, chunk=True):
        plist = _as_list(passages)
        self.src = [_text_of(p) for p in plist]
        self.tools = [_tool_of(p) for p in plist]  # tool name per passage (tool outputs), else None
        self.items, self.where = [], []  # where[k] = (passage, start of the chunk in the passage text, prefix length)
        for p, (title, text) in enumerate(self.src):
            if self.tools[p]:  # a tool output: one item under its header line, read in lines
                prefix = f"[Tool output: {self.tools[p]}]\n"
                self.items.append(prefix + text)
                self.where.append((p, 0, len(prefix)))
                continue
            ranges = [(0, len(text))]
            if chunk and len(text.split()) > SPLIT_OVER:
                ranges = chunk_ranges(text) or ranges
            prefix = f"{title}: " if title else ""
            for a, b in ranges:
                self.items.append(prefix + text[a:b])
                self.where.append((p, a, len(prefix)))

    def originals(self):
        """The caller's passages as a reader would see them uncompressed ('Title: text' where a title was given)."""
        return [f"{t}: {x}" if t and not self.tools[k] else x for k, (t, x) in enumerate(self.src)]

    def finish(self, blocks, spans):
        """Kept text per caller passage, and spans in the caller's text: (passage, start, end); a kept title is
        (passage, -1, -1)."""
        out_spans, by_item = [], {}
        for k, s, e in spans:
            p, a, L = self.where[k]
            if self.tools[p] and e <= L:  # a tool output's header is ours, not the caller's text
                continue
            sp = (p, -1, -1) if e <= L else (p, a + max(s, L) - L, a + e - L)
            if sp not in by_item.setdefault(k, []):
                by_item[k].append(sp)
        kept = [""] * len(self.src)
        last = {}  # passage -> end of its last kept span
        for k, block in enumerate(blocks):
            if not block:
                continue
            p = self.where[k][0]
            if self.tools[p]:  # drop the header line the model read; the rest is the caller's own lines
                block = block[self.where[k][2]:] if block.startswith(self.items[k][:self.where[k][2]]) else block
            title = self.src[p][0]
            mine = by_item.get(k, [])
            body = [sp for sp in mine if sp[1] >= 0]
            if kept[p]:
                mine = body  # the title is shown once, in front of the passage's first kept chunk
                if title and block.startswith(title + ":"):
                    block = block[len(title) + 1:].lstrip()
                text = self.src[p][1]
                gap = text[last[p]:body[0][1]] if body and p in last and body[0][1] >= last[p] else None
                kept[p] += gap if gap is not None and not gap.strip() else " … "  # adjacent chunks: own whitespace
                kept[p] += block
            else:
                kept[p] = block
            if body:
                last[p] = body[-1][2]
            out_spans += [sp for sp in mine if not (sp[1] < 0 and sp in out_spans)]
        return kept, out_spans
