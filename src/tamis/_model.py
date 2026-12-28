"""The encoder: per-character relatedness of every passage to the question.

One ModernBERT token-classification model with two outputs per token: a word score (channel 0) and a sentence score
(channel 1, averaged over each sentence's tokens). The question and the passages are read together, packed in order
into windows of up to 4,096 tokens (question included); a passage longer than a window is split at sentence bounds.
The two channels are z-normalised over the whole question and averaged.
"""
import bisect

import numpy as np

from ._text import item_sentences, sentences_in

MAX_LEN = 4096  # tokens per window, question included (as evaluated)
SEP = "\n\n"    # between passages inside a window


def pick_device(device=None):
    import torch
    if device:
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def pieces_of(items, tok, room):
    """(passage, a, b) character ranges that each fit in `room` tokens: whole passages, or runs of sentences of a long
    passage."""
    out = []
    for i, it in enumerate(items):
        if not it.strip():
            continue
        if len(tok(it, add_special_tokens=False)["input_ids"]) <= room:
            out.append((i, 0, len(it)))
            continue
        a, cur = None, 0
        for _, s, e in item_sentences(it):
            n = len(tok(it[s:e], add_special_tokens=False)["input_ids"])
            if a is not None and cur + n > room:
                out.append((i, a, s))
                a, cur = None, 0
            if a is None:
                a = s
            cur += n
        if a is not None:
            out.append((i, a, len(it)))
    return out


def windows(question, items, tok, max_len=MAX_LEN):
    """Pieces packed in order into windows that fit with the question."""
    room = max_len - len(tok(question)["input_ids"]) - 8
    wins, cur, used = [], [], 0
    for p in pieces_of(items, tok, room):
        n = len(tok(items[p[0]][p[1]:p[2]], add_special_tokens=False)["input_ids"]) + 2
        if cur and used + n > room:
            wins.append(cur)
            cur, used = [], 0
        cur.append(p)
        used += n
    if cur:
        wins.append(cur)
    return wins


def encode(tok, question, items, win, max_len=MAX_LEN):
    """Token ids for one window, and per token its (passage, char start, char end) or None (question, special
    tokens)."""
    context, spans = "", []
    for i, a, b in win:
        if context:
            context += SEP
        spans.append((len(context), i, a))
        context += items[i][a:b]
    enc = tok(question, context, truncation="only_second", max_length=max_len, return_offsets_mapping=True)
    seq = enc.sequence_ids()
    where = []
    for t, (s, e) in enumerate(enc["offset_mapping"]):
        if seq[t] != 1 or e <= s:
            where.append(None)
            continue
        k = max(j for j, sp in enumerate(spans) if sp[0] <= s)
        c0, i, a = spans[k]
        where.append((i, a + s - c0, a + e - c0))
    return enc["input_ids"], where


def zmix(a, b):
    """Per-question z-average of two per-character score lists."""
    fa, fb = np.concatenate([x.astype("float64") for x in a]), np.concatenate([x.astype("float64") for x in b])
    ma, sa, mb, sb = np.nanmean(fa), np.nanstd(fa) or 1.0, np.nanmean(fb), np.nanstd(fb) or 1.0
    return [(((x.astype("float64") - ma) / sa + (y.astype("float64") - mb) / sb) / 2).astype(np.float16)
            for x, y in zip(a, b)]


class Encoder:
    """Loads the model once; scores (question, passages) pairs."""

    def __init__(self, path, device=None, max_len=MAX_LEN, revision=None):
        import torch
        from transformers import AutoModelForTokenClassification, AutoTokenizer
        self.torch = torch
        self.device = pick_device(device)
        self.max_len = max_len
        from transformers.utils import logging as hf_logging
        level = hf_logging.get_verbosity()
        hf_logging.set_verbosity_error()  # a quiet first run
        try:
            kw = {"revision": revision} if revision else {}  # a local folder ignores it
            try:  # a local folder, or a Hugging Face id already in the HF cache (as `hf download <id>` leaves it)
                self.tok = AutoTokenizer.from_pretrained(path, local_files_only=True, **kw)
                model = AutoModelForTokenClassification.from_pretrained(path, local_files_only=True, **kw)
            except OSError:  # not cached yet: download once into the HF cache
                self.tok = AutoTokenizer.from_pretrained(path, **kw)
                model = AutoModelForTokenClassification.from_pretrained(path, **kw)
            self.model = model.eval().to(self.device)
        finally:
            hf_logging.set_verbosity(level)

    def channels(self, question, items):
        """(sentence channel, word channel): one float16 array per passage, one value per character (NaN where no
        token covers it)."""
        otok = [np.full(len(it), np.nan) for it in items]
        sents = [sentences_in(it, 0, len(it)) for it in items]
        starts = [[s for s, _, _ in v] for v in sents]
        sums = [np.zeros(len(v)) for v in sents]
        cnts = [np.zeros(len(v)) for v in sents]
        for win in windows(question, items, self.tok, self.max_len):
            ids, where = encode(self.tok, question, items, win, self.max_len)
            with self.torch.no_grad():
                lo = self.model(input_ids=self.torch.tensor([ids], device=self.device)).logits[0].float().cpu().numpy()
            for (v0, v1), w in zip(lo, where):
                if w is None:
                    continue
                i, s, e = w
                seg = otok[i][s:e]
                otok[i][s:e] = np.where(np.isnan(seg), v0, np.maximum(seg, v0))
                n = bisect.bisect_right(starts[i], s) - 1
                for k in range(max(0, n), min(len(sents[i]), n + 2)):
                    if s < sents[i][k][1] and e > sents[i][k][0]:
                        sums[i][k] += v1
                        cnts[i][k] += 1
                        break
        osent = [np.full(len(it), np.nan) for it in items]
        for i, v in enumerate(sents):
            for k, (s, e, _) in enumerate(v):
                if cnts[i][k]:
                    osent[i][s:e] = sums[i][k] / cnts[i][k]
        return [x.astype("float16") for x in osent], [x.astype("float16") for x in otok]

    def scores(self, question, items):
        """Per-character relatedness per passage: the two channels, z-mixed."""
        return zmix(*self.channels(question, items))
