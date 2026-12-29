"""Evaluate Tamis (and any other compressor) on your own questions, the way the paper's fresh sets were scored.

    python benchmarks/evaluate.py questions.jsonl                          # full context, no context, Tamis at 10x
    python benchmarks/evaluate.py questions.jsonl --arms full,none,tamis@4x,tamis@10x,tamis@2000t
    python benchmarks/evaluate.py questions.jsonl --method mine=my_module:compress --arms full,none,tamis@10x,mine@10x

Input: one JSON object per line with "question", "answers" (a list of acceptable answers, or one string) and either
"passages" (a list of strings, e.g. "Title: text") or "context" (one string). An "id" is optional.

Each arm's kept text is read by the same reader (default Qwen3-4B-Instruct-2507, greedy, at most 48 answer tokens)
and graded without a judge: correct if the answer's token F1 with a reference is at least 0.5 or the answer contains
a reference. Budgets count the reader's tokens, each kept passage as `passage.strip() + "\\n"`, as in the paper.
The summary reports every arm on all rows and on the "counted" rows (right with the full context, wrong without
any), the paper's denominator, with each method's share of the full context's accuracy, its median compression,
how many inputs went over the budget, and Tamis's paired wins and losses (exact sign test) against each other arm.

--method name=module:function adds your compressor as arms name@<R>x / name@<N>t. The function is called as
function(question, passages, target_tokens) and returns the kept passages (a list of strings) or one string; it is
given the same budget as Tamis and its output is counted the same way (never cut).

The prompt follows the paper's layout: a system turn with a short instruction, a "Context:" header and the kept
passages, then the question with " Answer with just the answer, in a few words." The paper's runs used the same
layout with slightly different wording in the system turn.
"""
import argparse
import hashlib
import importlib
import json
import os
import re
import statistics
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import READER, Reader, append, correct, load_done, sign_p, token_f1  # noqa: E402

SYSTEM = "Answer from the context below. For multipart questions, address every requested part. If you do not know, say so."
HEADER = "Context:"
SHORT = " Answer with just the answer, in a few words."
MAX_ANSWER = 48
ARM = re.compile(r"(?P<name>[A-Za-z0-9_\-]+)@(?P<n>\d+(?:\.\d+)?)(?P<unit>x|t)")


def load_rows(path):
    rows = []
    for n, line in enumerate(open(path, encoding="utf-8")):
        if not line.strip():
            continue
        d = json.loads(line)
        ps = d.get("passages")
        if ps is None:
            ps = [d["context"]]
        refs = d["answers"] if isinstance(d["answers"], list) else [d["answers"]]
        rid = str(d.get("id") or hashlib.sha1(f"{n}\x1e{d['question']}".encode()).hexdigest()[:12])
        rows.append({"id": rid, "question": d["question"], "passages": [p for p in ps if p.strip()], "answers": refs})
    return rows


def prompt_ids(reader, kept, question):
    system = f"{SYSTEM}\n\n{HEADER}\n" + "".join(p.strip() + "\n" for p in kept)
    return reader.chat_ids([{"role": "system", "content": system}, {"role": "user", "content": question + SHORT}])


class Arms:
    def __init__(self, arms, tok, methods, model=None, device=None):
        self.arms, self.tok, self.methods, self.tamis = arms, tok, methods, None
        if any(a.startswith("tamis@") for a in arms):
            from tamis import Tamis
            self.tamis = Tamis(model, device=device, tokenizer=tok, fail_open=False)

    def count(self, kept):
        return sum(len(self.tok.encode(p.strip() + "\n", add_special_tokens=False)) for p in kept if p.strip())

    def kept(self, arm, question, passages):
        """(kept passages, budget or None)"""
        if arm == "full":
            return passages, None
        if arm == "none":
            return [], None
        m = ARM.fullmatch(arm)
        if not m:
            raise SystemExit(f"unknown arm {arm!r}: full, none, tamis@<R>x, tamis@<N>t or <method>@...")
        name, n, unit = m["name"], float(m["n"]), m["unit"]
        budget = int(n) if unit == "t" else max(1, int(self.count(passages) / n))
        if name == "tamis":
            out = self.tamis.compress(question, passages, target_tokens=budget)
            return [p for p in out.passages if p.strip()], budget
        if name not in self.methods:
            raise SystemExit(f"arm {arm!r}: no method named {name!r} (add --method {name}=module:function)")
        res = self.methods[name](question, list(passages), budget)
        res = [res] if isinstance(res, str) else list(res)
        return [p for p in res if p and p.strip()], budget


def summary(rows, arms, recs):
    full_ok = lambda r: recs.get((r["id"], "full"), {}).get("correct")  # noqa: E731
    none_ok = lambda r: recs.get((r["id"], "none"), {}).get("correct")  # noqa: E731
    sets = [("all rows", rows)]
    if "full" in arms and "none" in arms:
        sets.append(("counted rows (full right, none wrong)", [r for r in rows if full_ok(r) and not none_ok(r)]))
    for title, rs in sets:
        print(f"\n{title}: n = {len(rs)}")
        print("| Arm | accuracy % | share of full % | mean F1 | median compression | over budget |")
        print("|---|---|---|---|---|---|")
        full_acc = None
        for a in arms:
            have = [r for r in rs if (r["id"], a) in recs]
            if len(have) < len(rs):
                print(f"| {a} | {len(have)} of {len(rs)} read | | | | |")
                continue
            acc = 100 * sum(recs[(r["id"], a)]["correct"] for r in rs) / max(1, len(rs))
            full_acc = acc if a == "full" else full_acc
            f1 = sum(recs[(r["id"], a)]["f1"] for r in rs) / max(1, len(rs))
            ratios = [recs[(r["id"], a)]["full_tokens"] / max(1, recs[(r["id"], a)]["kept_tokens"])
                      for r in rs if recs[(r["id"], a)]["budget"] is not None]
            over = sum(recs[(r["id"], a)]["budget"] is not None and
                       recs[(r["id"], a)]["kept_tokens"] > recs[(r["id"], a)]["budget"] for r in rs)
            share = f"{100 * acc / full_acc:.1f}" if full_acc else "—"
            med = f"{statistics.median(ratios):.1f}x" if ratios else "—"
            print(f"| {a} | {acc:.1f} | {share} | {f1:.3f} | {med} | {over if ratios else '—'} |")
        for a in (x for x in arms if x.startswith("tamis@")):
            for b in (x for x in arms if x != a and x not in ("full", "none")):
                if all((r["id"], a) in recs and (r["id"], b) in recs for r in rs):
                    w = sum(recs[(r["id"], a)]["correct"] and not recs[(r["id"], b)]["correct"] for r in rs)
                    l_ = sum(recs[(r["id"], b)]["correct"] and not recs[(r["id"], a)]["correct"] for r in rs)
                    gap = 100 * (w - l_) / max(1, len(rs))
                    print(f"{a} minus {b}: {gap:+.1f} points ({w} won, {l_} lost, sign test p = {sign_p(w, l_):.3f})")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("data", help="JSON lines: question, answers, passages (or context)")
    ap.add_argument("--arms", default="full,none,tamis@10x")
    ap.add_argument("--method", action="append", default=[], help="name=module:function (repeatable)")
    ap.add_argument("--out", help="one line per read; reruns resume from it (default: <data>.results.jsonl)")
    ap.add_argument("--reader", default=READER)
    ap.add_argument("--backend", choices=["mlx", "transformers"], help="default: mlx if installed, else transformers")
    ap.add_argument("--device", help="Tamis and transformers device: cuda, mps or cpu (default: the first available)")
    ap.add_argument("--model", help="Tamis weights: a Hugging Face id or folder (default: the published model)")
    ap.add_argument("--limit", type=int, help="only the first N rows")
    args = ap.parse_args()
    arms = args.arms.split(",")
    out = args.out or os.path.splitext(args.data)[0] + ".results.jsonl"
    methods = {}
    for spec in args.method:
        name, _, target = spec.partition("=")
        mod, _, fn = target.partition(":")
        methods[name] = getattr(importlib.import_module(mod), fn)

    rows = load_rows(args.data)[:args.limit]
    done = load_done(out)
    todo = [r for r in rows if any((r["id"], a) not in done for a in arms)]
    if todo:
        reader = Reader(args.reader, backend=args.backend, device=args.device)
        from transformers import AutoTokenizer
        A = Arms(arms, AutoTokenizer.from_pretrained(args.reader), methods, args.model, args.device)
        t0 = time.time()
        for n, r in enumerate(todo, 1):
            full_tokens = A.count(r["passages"])
            for a in arms:
                if (r["id"], a) in done:
                    continue
                kept, budget = A.kept(a, r["question"], r["passages"])
                answer = reader.generate(prompt_ids(reader, kept, r["question"]), MAX_ANSWER)
                f1 = token_f1(answer, r["answers"])
                rec = {"id": r["id"], "arm": a, "answer": answer, "f1": round(f1, 4),
                       "correct": bool(correct(answer, r["answers"], f1)), "kept_tokens": A.count(kept),
                       "full_tokens": full_tokens, "budget": budget}
                append(out, rec)
                done[(r["id"], a)] = rec
            if n % 10 == 0:
                print(f"{n}/{len(todo)} rows ({time.time() - t0:.0f}s)", flush=True)
    summary(rows, arms, done)
    print(f"\nreads: {out}")


if __name__ == "__main__":
    main()
