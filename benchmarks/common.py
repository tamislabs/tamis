"""Shared pieces of the evaluation scripts: the reader (greedy decoding) and the answer scores.

The paper's reader is Qwen3-4B-Instruct-2507 in bfloat16 with greedy decoding. With `--backend mlx` (the default on a
Mac when mlx-lm is installed) it runs through mlx-lm, as the paper's runs did; `--backend transformers` runs it with
PyTorch on CUDA, MPS or CPU. Backends and dtypes can change a few answers, so expect small differences there.
"""
import json
import math
import os
import re
import string
from collections import Counter

READER = "Qwen/Qwen3-4B-Instruct-2507"


def default_backend():
    try:
        import mlx_lm  # noqa: F401
        return "mlx"
    except ImportError:
        return "transformers"


class Reader:
    """Greedy decoding with a chat model. generate(ids, max_new) -> answer text."""

    def __init__(self, model=READER, backend=None, device=None):
        self.backend = backend or default_backend()
        if self.backend == "mlx":
            import mlx.core as mx
            from mlx_lm import load
            self.mx = mx
            mx.set_cache_limit(int(os.environ.get("TAMIS_EVAL_MLX_CACHE_GB", 2)) << 30)
            if os.environ.get("TAMIS_EVAL_MLX_LIMIT_GB"):
                mx.set_memory_limit(int(os.environ["TAMIS_EVAL_MLX_LIMIT_GB"]) << 30)
            self.model, self.tok = load(model)
            self.eos = set(self.tok.eos_token_ids)
        elif self.backend == "transformers":
            import torch
            from transformers import AutoModelForCausalLM, AutoTokenizer
            self.torch = torch
            if device is None:
                device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
            self.device = device
            self.tok = AutoTokenizer.from_pretrained(model)
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=torch.bfloat16).to(device).eval()
            eos = self.model.generation_config.eos_token_id
            self.eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.tok.eos_token_id}
        else:
            raise ValueError("backend must be 'mlx' or 'transformers'")

    def chat_ids(self, messages):
        text = self.tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return self.tok.encode(text, add_special_tokens=False)

    def generate(self, ids, max_new):
        if self.backend == "mlx":
            from mlx_lm.models.cache import make_prompt_cache
            mx, cache, out = self.mx, make_prompt_cache(self.model), []
            logits = self.model(mx.array([ids]), cache=cache)[:, -1, :]
            for _ in range(max_new):
                t = int(mx.argmax(logits, axis=-1).item())
                if t in self.eos:
                    break
                out.append(t)
                logits = self.model(mx.array([[t]]), cache=cache)[:, -1, :]
            mx.clear_cache()
            return self.tok.decode(out)
        torch = self.torch
        with torch.no_grad():
            x = torch.tensor([ids], device=self.device)
            y = self.model.generate(x, attention_mask=torch.ones_like(x), max_new_tokens=max_new, do_sample=False,
                                    temperature=None, top_p=None, top_k=None, eos_token_id=sorted(self.eos),
                                    pad_token_id=self.tok.pad_token_id or self.tok.eos_token_id)
        new = [t for t in y[0, len(ids):].tolist() if t not in self.eos]
        return self.tok.decode(new)


# ---------------------------------------------------------------- scores (the paper's fresh-set grading)

WORD = re.compile(r"[a-z0-9]+")
NUMBER_WORDS = {w: str(i) for i, w in enumerate(
    "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen "
    "eighteen nineteen twenty".split())}


def token_f1(pred, refs):
    """Best token F1 of the answer against any reference (lower case, runs of letters and digits)."""
    p = WORD.findall(pred.lower())
    best = 0.0
    for ref in refs:
        r = WORD.findall(ref.lower())
        common = sum(min(p.count(w), r.count(w)) for w in set(r))
        if common:
            prec, rec = common / len(p), common / len(r)
            best = max(best, 2 * prec * rec / (prec + rec))
    return best


def correct(answer, refs, f1=None):
    """F1 >= 0.5, or a reference stated in full inside a longer answer. Number words count as digits."""
    f1 = token_f1(answer, refs) if f1 is None else f1
    norm = lambda t: " ".join(NUMBER_WORDS.get(w, w) for w in WORD.findall(t.lower()))  # noqa: E731
    return f1 >= 0.5 or any(norm(r) and f" {norm(r)} " in f" {norm(answer)} " for r in refs)


# ---------------------------------------------------------------- scores (LongBench's QA-F1)

PUNCT = set(string.punctuation)


def lb_normalize(s):
    s = "".join(ch for ch in s.lower() if ch not in PUNCT)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def lb_qa_f1(prediction, answers):
    """LongBench's metrics.qa_f1_score, best over the gold answers."""
    pred = lb_normalize(prediction).split()
    best = 0.0
    for a in answers:
        gold = lb_normalize(a).split()
        same = sum((Counter(pred) & Counter(gold)).values())
        if same:
            p, r = same / len(pred), same / len(gold)
            best = max(best, 2 * p * r / (p + r))
    return best


# ---------------------------------------------------------------- small helpers

def sign_p(wins, losses):
    """Exact two-sided sign test on the questions where two arms differ."""
    n, k = wins + losses, min(wins, losses)
    return 1.0 if n == 0 else min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def load_done(path):
    """Records already written to a results file: {(row id, arm): record}."""
    done = {}
    if path and os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            d = json.loads(line)
            done[(d["id"], d["arm"])] = d
    return done


def append(path, rec):
    with open(path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
