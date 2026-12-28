"""Public API: Tamis (a loaded model) and compress() (a one-call shortcut)."""
import os
import time
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Tuple

from ._inputs import Layout
from ._select import compress_scored, count_blocks

# The weights used when no model is given: $TAMIS_MODEL, else DEFAULT_MODEL (a Hugging Face id, downloaded once and
# cached). The weights are not published yet, so DEFAULT_MODEL is empty and a local folder is needed for now.
# At upload it becomes "tamislabs/tamis" with a pinned revision (release checklist); kept empty until then so the
# error below stays clear instead of a download failure.
DEFAULT_MODEL = ""
# The Hugging Face commit of DEFAULT_MODEL that this release was tested with. It is used whenever DEFAULT_MODEL is
# loaded without an explicit revision, so a later upload to the same repo never changes this release's output.
# Set at upload together with DEFAULT_MODEL; empty means the latest commit.
DEFAULT_REVISION = ""
MIN_INPUT_TOKENS = 0  # inputs at or under this many tokens come back unchanged ('short'); 0 = compress everything
# (owner 2026-12-26: the earlier 300 was a judgement call with no measurement behind it)


def resolve_model(model: Optional[str] = None, revision: Optional[str] = None) -> Tuple[str, Optional[str]]:
    """(model id or folder, revision) to load: `model`, else $TAMIS_MODEL, else DEFAULT_MODEL. The default model is
    pinned to DEFAULT_REVISION unless a revision is given; any other model loads `revision` (None = latest)."""
    path = model or os.environ.get("TAMIS_MODEL") or DEFAULT_MODEL
    if not revision and path and path == DEFAULT_MODEL and DEFAULT_REVISION:
        revision = DEFAULT_REVISION
    return path, revision or None


@dataclass
class CompressResult:
    """What compress() returns. Use it as a string (`str(result)`, f-strings) to get the kept text.

    text:         kept text of every passage that kept something, in input order, separated by a blank line
    passages:     kept text per input passage ('' where nothing was kept), aligned with the input
    spans:        (passage, start, end) character ranges of your passages' text that the kept text quotes, in reading
                  order; a passage title kept in front is (passage, -1, -1)
    full_tokens:  tokens in the input, as the token counter measures them
    kept_tokens:  tokens in the kept text, measured the same way
    budget:       the token budget the kept text had to fit
    skipped:      None if compressed; else why the input came back unchanged, one of a stable set: 'short' (under
                  min_input_tokens), 'fits' (already within the budget) or 'error: ...' (fail-open; the message follows)
    seconds:      time taken
    ratio:        the compression achieved, full_tokens / kept_tokens (the ratio= argument is the target)
    meta:         timing and chunk details for debugging; unstable, may change in any release, not in to_dict()
    """
    text: str
    passages: List[str]
    spans: List[Tuple[int, int, int]]
    full_tokens: int
    kept_tokens: int
    budget: int
    skipped: Optional[str] = None
    seconds: float = 0.0
    meta: dict = field(default_factory=dict)

    @property
    def ratio(self) -> float:
        """Achieved compression: full_tokens / kept_tokens."""
        return self.full_tokens / max(1, self.kept_tokens)

    @property
    def saved_tokens(self) -> int:
        return self.full_tokens - self.kept_tokens

    def to_dict(self) -> dict:
        return {"text": self.text, "passages": self.passages, "spans": [list(s) for s in self.spans],
                "full_tokens": self.full_tokens, "kept_tokens": self.kept_tokens, "budget": self.budget,
                "ratio": round(self.ratio, 2), "saved_tokens": self.saved_tokens, "skipped": self.skipped,
                "seconds": round(self.seconds, 3)}

    def __str__(self):
        return self.text


def token_counter(tokenizer: Any) -> Callable[[str], int]:
    """A function str -> token count from: a function; a Hugging Face tokenizer; a tiktoken encoding; or a name
    (a tiktoken model or encoding name such as 'gpt-4o' or 'o200k_base', else a Hugging Face tokenizer id)."""
    if isinstance(tokenizer, str):
        try:
            import tiktoken
            try:
                tokenizer = tiktoken.encoding_for_model(tokenizer)
            except KeyError:
                tokenizer = tiktoken.get_encoding(tokenizer)
        except (ImportError, KeyError, ValueError):
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(tokenizer)
    enc = getattr(tokenizer, "encode", None)
    if enc is None:
        if callable(tokenizer):
            return lambda s: int(tokenizer(s))
        raise TypeError("tokenizer must be a function str -> int, a tokenizer with .encode, or a name")
    if hasattr(tokenizer, "eot_token"):  # tiktoken: count special-token text as plain text
        return lambda s: len(enc(s, disallowed_special=()))
    try:
        enc("a", add_special_tokens=False)
        return lambda s: len(enc(s, add_special_tokens=False))
    except TypeError:
        return lambda s: len(enc(s))


class Tamis:
    """A loaded Tamis model. Load it once (at startup) and reuse it.

        from tamis import Tamis
        tamis = Tamis()                                    # default weights (or Tamis("/path/to/model"))
        out = tamis.compress("Who trained the horse?", passages, ratio=10)
        prompt = f"Context:\\n{out}\\n\\nQuestion: Who trained the horse?"

    model:            a Hugging Face id or local folder (default: $TAMIS_MODEL, else the published weights)
    revision:         the Hugging Face commit, tag or branch to load (default: the commit this release was tested
                      with when the default model is used, else the latest); ignored for a local folder
    device:           'cuda', 'mps' or 'cpu' (default: the first one available)
    tokenizer:        how budgets and ratios count tokens: your LLM's tokenizer, a name like 'gpt-4o', or a function
                      str -> int (default: the model's own tokenizer)
    min_input_tokens: inputs of at most this many tokens come back unchanged (default 0: compress everything);
                      counted with `tokenizer` when one is given. A skipped input comes back whole, so it can
                      exceed target_tokens
    fail_open:        on an error while compressing, return the input unchanged (result.skipped says why) instead of
                      raising; loading errors always raise

    Threads: compress() runs model forward passes; give each thread its own Tamis, or share one behind a lock.
    """

    def __init__(self, model: Optional[str] = None, device: Optional[str] = None, tokenizer: Any = None,
                 min_input_tokens: int = MIN_INPUT_TOKENS, fail_open: bool = True, revision: Optional[str] = None,
                 _encoder: Any = None):
        encoder = _encoder  # private hook (tests, stand-in scorers); not part of the public API
        if encoder is None:
            from ._model import Encoder
            path, revision = resolve_model(model, revision)
            if not path:
                raise ValueError("no model given: pass a model folder, e.g. Tamis('/path/to/model'), or set "
                                 "TAMIS_MODEL (the default weights are not published yet)")
            encoder = Encoder(path, device=device, revision=revision)
        self.encoder = encoder
        self.count = token_counter(tokenizer) if tokenizer is not None else self._encoder_count
        self.min_input_tokens = min_input_tokens
        self.fail_open = fail_open

    @classmethod
    def from_pretrained(cls, model: Optional[str] = None, **kwargs) -> "Tamis":
        """Same as Tamis(model, ...), named as in Hugging Face libraries."""
        return cls(model, **kwargs)

    def _encoder_count(self, s: str) -> int:
        return len(self.encoder.tok.encode(s, add_special_tokens=False))

    def compress(self, question: str, passages: Any, ratio: float = 10.0,
                 target_tokens: Optional[int] = None) -> CompressResult:
        """Keep what `question` needs from `passages`, verbatim.

        passages:       a string, or a list (best first) of strings, {'title', 'text'} dicts, or LangChain /
                        LlamaIndex / Haystack documents; long documents are split into chunks automatically.
                        {'text', 'tool'} dicts (coding-agent tool outputs, kept in whole lines) are experimental:
                        their behaviour may change in a minor release
        ratio:          keep about 1/ratio of the input tokens (10 = a tenth)
        target_tokens:  a token budget instead of a ratio
        """
        t0 = time.perf_counter()
        if not isinstance(question, str) or not question.strip():
            raise ValueError("compress needs a question: Tamis keeps what that question needs")
        if target_tokens is None and (not ratio or ratio < 1):
            raise ValueError("ratio must be at least 1")
        lay = Layout(passages)
        full_text = lay.originals()
        if not any(x.strip() for x in full_text):
            raise ValueError("no passage text")
        full = count_blocks(full_text, self.count)
        budget = max(1, int(target_tokens)) if target_tokens is not None else max(1, int(full / float(ratio)))

        def unchanged(why):
            spans = [(p, 0, len(x)) for p, (_, x) in enumerate(lay.src) if x.strip()]
            return CompressResult("\n\n".join(x.strip() for x in full_text if x.strip()), full_text, spans, full, full,
                                  budget, why, time.perf_counter() - t0)
        if full <= budget:
            return unchanged("fits")
        if full <= self.min_input_tokens:
            return unchanged("short")
        try:
            t1 = time.perf_counter()
            scores = self.encoder.scores(question, lay.items)
            t2 = time.perf_counter()
            kept, spans = compress_scored(question, lay.items, scores, budget, self.count, finish=lay.finish)
        except Exception as e:  # noqa: BLE001 - fail open by design
            if not self.fail_open:
                raise
            return unchanged(f"error: {type(e).__name__}: {e}")
        t3 = time.perf_counter()
        return CompressResult("\n\n".join(b.strip() for b in kept if b.strip()), kept, spans, full,
                              count_blocks(kept, self.count), budget, None, t3 - t0,
                              {"score_seconds": t2 - t1, "select_seconds": t3 - t2, "chunks": len(lay.items)})


_LOADED: dict = {}
_COUNTERS: dict = {}


def compress(question: str, passages: Any, ratio: float = 10.0, target_tokens: Optional[int] = None,
             model: Optional[str] = None, device: Optional[str] = None, tokenizer: Any = None,
             revision: Optional[str] = None, min_input_tokens: int = MIN_INPUT_TOKENS,
             fail_open: bool = True) -> CompressResult:
    """One call. The model is loaded on the first call and kept for later calls in the same process
    (pass `tokenizer` as a name or a function so calls share one loaded model). The other arguments are as in Tamis
    and Tamis.compress."""
    path, revision = resolve_model(model, revision)
    key = (path, revision, device)
    if key not in _LOADED:
        _LOADED[key] = Tamis(path or None, device=device, revision=revision)
    t = _LOADED[key]
    if tokenizer is None:
        count = t.count
    elif isinstance(tokenizer, str):
        count = _COUNTERS.get(tokenizer) or _COUNTERS.setdefault(tokenizer, token_counter(tokenizer))
    else:
        count = token_counter(tokenizer)
    view = Tamis.__new__(Tamis)  # same loaded model; this call's token counter and settings
    view.__dict__.update(t.__dict__, count=count, min_input_tokens=min_input_tokens, fail_open=fail_open)
    return view.compress(question, passages, ratio=ratio, target_tokens=target_tokens)
