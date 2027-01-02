"""Selection: from per-character scores to the kept text, within a token budget.

Word records carry a z-scored relatedness; every sentence is cut into word units (up to 4 content words plus the glue
words before them); units are ranked by their best word, plus a bonus for rare question words found as they are,
minus a small penalty for later passages. The best units are kept until the budget is used, then rendered verbatim
with the passage's title in front and ' … ' between pieces that are not adjacent. A kept piece that would start or end
inside an inline code span (`like_this()`) is widened to the whole span.

Tool outputs (passages under a "[Tool output: <tool>]" header line) are selected in whole lines instead: each line is
one candidate, ranked by its best content word plus the bonus of its LINE_EXACT_MAX rarest question words found as
they are, and rendered with its indentation, under the header, with a "…" line where lines were left out.
"""
import math
import re

import numpy as np

from ._text import (TOOL_HEADER, UNIT_NEG, WORD, content_words, header_of, is_content, item_lines, item_sentences,
                    perspective, stem, tool_item)

# the evaluated settings
RHO = 5.0           # rank prior: a unit in passage i loses log(1 + i / RHO)
EXACT_BONUS = 1.0   # per question word found as it is, weighted by its rarity across the passages
ALPHA = 0.2         # for questions about the user (I / my / me), units in assistant turns score + log(ALPHA)
LINE_EXACT_MAX = 4  # tool outputs: the exact-match bonus of at most this many distinct question words per line
CLOSE_MARKS = set(".,;:!?)]}\"'’”%")
OPEN_MARKS = set("([{\"'‘“")
CODE_SPAN = re.compile(r"`[^`\n]{1,200}`")  # an inline code span: a backtick pair on one line, 1-200 characters inside


def prepare(question, items, scores):
    """Word records per passage with z-scored relatedness. scores: one per-character float array per passage."""
    q_stems = content_words(question)
    recs = []
    for i, (item, sc) in enumerate(zip(items, scores)):
        for si, (role, s, e) in enumerate(item_sentences(item)):
            for m in WORD.finditer(item, s, e):
                w = m.group(0)
                seg = sc[m.start():m.end()]
                val = np.nanmax(seg) if np.any(~np.isnan(seg)) else np.nan
                recs.append({"item": i, "sent": si, "role": role, "start": m.start(), "end": m.end(), "w": w,
                             "content": is_content(w), "raw": val, "exact": is_content(w) and stem(w) in q_stems})
    # context rarity: in how many passages does a content stem occur
    df = {}
    for i in range(len(items)):
        for st in {stem(r["w"]) for r in recs if r["item"] == i and r["content"]}:
            df[st] = df.get(st, 0) + 1
    n = max(len(items), 1)
    for r in recs:
        r["idf"] = float(np.log((n + 1) / (df.get(stem(r["w"]), 0) + 0.5)) / np.log((n + 1) / 1.5)) if r["content"] else 0.0
    vals = np.array([r["raw"] for r in recs if r["content"] and not np.isnan(r["raw"])])
    mu, sd = (vals.mean(), vals.std() + 1e-9) if len(vals) > 1 else (0.0, 1.0)
    for r in recs:
        r["z"] = (r["raw"] - mu) / sd if not np.isnan(r["raw"]) else -9.0
    return recs


def sentence_units(item, words):
    """Word units of one sentence: a run of up to 4 content words (numbers and negations count) with only spaces or
    hyphens between them, plus the glue words before it; words with no whitespace between them ('src/foo/bar.py',
    'U.S.') stay in one unit; the last unit also takes the sentence's trailing words.
    Returns [(lo, hi, content word indices)] over the sentence's word records."""
    groups, cur, last = [], [], None
    for k, r in enumerate(words):
        probe = r["content"] or r["w"].lower() in UNIT_NEG
        if cur and last == k - 1 and not re.search(r"\s", item[words[k - 1]["end"]:r["start"]]):
            if probe:
                cur.append(k)
            last = k
            continue
        joined = bool(cur) and re.fullmatch(r"[ \-]*", item[words[cur[-1]]["end"]:r["start"]]) is not None
        if probe and joined and len(cur) < 4:
            cur.append(k)
            last = k
            continue
        if cur:
            groups.append(cur)
            cur = []
        if probe:
            cur = [k]
            last = k
    if cur:
        groups.append(cur)
    return [(groups[n - 1][-1] + 1 if n else 0, len(words) - 1 if n == len(groups) - 1 else g[-1], g)
            for n, g in enumerate(groups)]


def select(question, items, recs, budget_words, header=True, punct=True, whole=True, code=True):
    """(kept text per passage ('' if nothing kept), source spans) for an inner budget of `budget_words` words of units."""
    by_sent = {}
    for r in recs:
        by_sent.setdefault((r["item"], r["sent"]), []).append(r)
    self_q = ALPHA != 1.0 and perspective(question) == "self"
    units = []
    for (i, si), words in by_sent.items():
        if tool_item(items[i]):  # a tool output: whole lines; its header line is shown by render, never a candidate
            if si == 0:
                continue
            zs = [r["z"] for r in words if r["content"]] or [r["z"] for r in words]
            ex = sorted({stem(r["w"]): r["idf"] for r in words if r["exact"]}.values(), reverse=True)[:LINE_EXACT_MAX]
            units.append((max(zs) + EXACT_BONUS * sum(ex) - math.log1p(i / RHO), i, si, 0, len(words) - 1))
            continue
        for lo, hi, g in sentence_units(items[i], words):
            score = max(words[k]["z"] for k in g) + sum(EXACT_BONUS * words[k]["idf"] for k in g if words[k]["exact"])
            score -= math.log1p(i / RHO)
            if self_q and words[g[0]]["role"] == "assistant":
                score += math.log(ALPHA)
            units.append((score, i, si, lo, hi))
    units.sort(key=lambda c: (-c[0], c[1], c[2], c[3]))
    chosen, used = {}, 0
    for _, i, si, lo, hi in units:
        ranges = chosen.setdefault((i, si), [])
        covered = set()
        for a, b in ranges:
            covered.update(range(a, b + 1))
        new = len(set(range(lo, hi + 1)) - covered)
        if new == 0 or (used + new > budget_words and used > 0):
            continue
        ranges.append([lo, hi])
        used += new
    return render(items, by_sent, chosen, header=header, punct=punct, whole=whole, code=code)


def item_header(item):
    """(end offset, text) of a passage's 'Title:' / '[Source: ...]' / 'Speaker:' prefix (not a user/assistant role), or
    None."""
    m = TOOL_HEADER.match(item)
    if m:  # a tool output's header is its "[Tool output: ...]" line
        return m.end(), item[:m.end()].rstrip("\n")
    h, end = header_of(item.split("\n", 1)[0])
    if h and h not in ("user", "assistant"):
        return end, item[:end]
    return None


def render(items, by_sent, chosen, header=True, punct=True, whole=True, code=True):
    """(text per passage, spans) from chosen word ranges; spans are (passage, start, end) character ranges of the
    passages that the text quotes, in reading order (a title put in front is the span (passage, 0, title end)).
    header: kept text that does not begin at the passage's title gets the title in front.
    punct: pieces include the punctuation right around them, and pieces adjacent in the passage are joined by the
    passage's own whitespace instead of ' … '.
    whole: kept text that starts inside the title shows the whole title instead of that part of it.
    code: a piece that starts or ends inside an inline code span is widened to the whole span, backticks included; a
    part already shown by the previous piece is not repeated (tool-output lines are kept whole anyway)."""
    blocks, spans = [], []
    for i, item in enumerate(items):
        pieces, last_role, first_start, prev_end, text = [], None, None, None, ""
        mine = []
        hw = item_header(item) if header and whole else None
        lines = item_lines(item) if tool_item(item) else None  # tool output: whole kept lines, joined by line breaks
        covered = None
        spans_code = [(m.start(), m.end()) for m in CODE_SPAN.finditer(item)] if code else []
        for key in sorted(k for k in chosen if k[0] == i and chosen[k]):
            words = by_sent[key]
            merged = []
            for a, b in sorted(chosen[key]):
                if merged and a <= merged[-1][1] + 1:
                    merged[-1][1] = max(merged[-1][1], b)
                else:
                    merged.append([a, b])
            for a, b in merged:
                role = words[a]["role"]
                s, e = words[a]["start"], words[b]["end"]
                if lines is not None and a == 0 and b == len(words) - 1:  # a whole line: its own span, indent included
                    s, e = lines[key[1]][1], lines[key[1]][2]
                elif punct:
                    while s > 0 and item[s - 1] in OPEN_MARKS:
                        s -= 1
                    while e < len(item) and item[e] in CLOSE_MARKS:
                        e += 1
                if spans_code and not (lines is not None and a == 0 and b == len(words) - 1):
                    for a0, b0 in spans_code:  # never cut inside an inline code span
                        if a0 < s < b0:
                            s = a0
                        if a0 < e < b0:
                            e = b0
                    if prev_end is not None and s < prev_end:  # widened into the previous piece: not repeated
                        s = prev_end
                    if s >= e:
                        continue
                if hw and first_start is None and s < hw[0]:
                    s, e = 0, max(e, len(hw[1].rstrip()))
                    covered = e
                elif covered is not None:
                    if e <= covered:
                        continue
                    s = max(s, covered)
                first_start = s if first_start is None else first_start
                label = f"{role}: " if role and role != last_role else ""
                piece = label + item[s:e]
                if not pieces:
                    text = piece
                elif lines is not None:  # next line as is; lines left out between show as one "…" line
                    text += ("\n" if prev_end is not None and s >= prev_end and not item[prev_end:s].strip() else "\n…\n") + piece
                elif punct and not label and prev_end is not None and s >= prev_end and not item[prev_end:s].strip():
                    text += item[prev_end:s] + piece
                else:
                    text += " … " + piece
                pieces.append(piece)
                mine.append((i, s, e))
                prev_end = e
                last_role = role or last_role
        if header and pieces:
            h = item_header(item)
            if h and first_start >= h[0]:
                text = h[1].strip() + ("\n" if lines is not None else " ") + text
                mine.insert(0, (i, 0, len(h[1].rstrip())))
        blocks.append(text)
        spans.extend(mine)
    return blocks, spans


def count_blocks(blocks, count):
    """Tokens a reader sees for the kept blocks: each non-empty block as `block.strip() + "\\n"`."""
    return sum(count(b.strip() + "\n") for b in blocks if b.strip())


def fit(make, budget, lo, hi, count, steps=14):
    """The largest inner budget in [lo, hi] whose output stays within `budget` tokens (binary search; the token count
    grows with the inner budget). make(inner budget) -> (blocks, anything); only the blocks are counted."""
    best = make(lo)
    if count_blocks(best[0], count) > budget:
        return best
    for _ in range(steps):
        mid = (lo + hi) / 2
        kept = make(mid)
        if count_blocks(kept[0], count) <= budget:
            best, lo = kept, mid
        else:
            hi = mid
    top = make(hi)
    return top if count_blocks(top[0], count) <= budget else best


def compress_scored(question, items, scores, budget_tokens, count, finish=None):
    """(kept text per passage, spans) within `budget_tokens` (as `count` measures them), from per-character scores.
    finish(blocks, spans) -> (blocks, spans) maps the output before it is counted (e.g. back to the caller's passages)."""
    recs = prepare(question, items, [np.asarray(s).astype("float64") for s in scores])
    total = sum(len(x.split()) for x in items)

    def make(b):
        blocks, spans = select(question, items, recs, max(1, int(b)))
        blocks = [x or "" for x in blocks]
        return finish(blocks, spans) if finish else (blocks, spans)
    return fit(make, budget_tokens, 1, total, count)
