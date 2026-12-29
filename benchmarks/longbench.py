"""Reproduce the paper's LongBench numbers for Tamis (appendix, "LongBench").

    pip install git+https://github.com/tamislabs/tamis huggingface_hub mlx-lm    # Mac; elsewhere transformers, not mlx-lm
    python benchmarks/longbench.py                  # Tamis at 2,000 tokens and at 10x (about an hour on a laptop GPU)
    python benchmarks/longbench.py --arms tamis@2000t,tamis@10x,full,none --out lb_results.jsonl

Setup, as in the paper:
- the six English question-answering tasks of LongBench (NarrativeQA, Qasper, MultiFieldQA-en, HotpotQA, 2WikiMQA,
  MuSiQue), 50 questions each in a fixed hash order (the same 300 rows; the script checks their ids);
- each context is cut to 32,000 reader tokens by removing the middle (LongBench's own rule), then split into passages:
  multi-document tasks at their "Passage N:" markers, each written "Title: text" in chunks of at most about 250 words;
  single-document tasks in chunks of the same size;
- Tamis keeps 2,000 reader tokens, or a tenth of the context (10x), counted with the reader's tokenizer;
- the reader is Qwen3-4B-Instruct-2507, greedy, with LongBench's own prompt and answer length per task, and answers
  are scored with LongBench's QA-F1; the table reports the six-task mean.
The paper quotes the 267 "clean" rows: 33 of the 300 are left out because a leak check found their question or
document in Tamis's training text (their ids are listed below). Both tables are printed.

Data: LongBench's data.zip from the Hugging Face dataset zai-org/LongBench (about 114 MB, downloaded once into
~/.cache/tamis-eval unless --data points to an unpacked copy). Prompts and answer lengths are LongBench's
config/dataset2prompt.json and dataset2maxlen.json (THUDM/LongBench, MIT licence), copied below.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
import zipfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import READER, Reader, append, lb_qa_f1, load_done, sign_p  # noqa: E402

TASKS = ["narrativeqa", "qasper", "multifieldqa_en", "hotpotqa", "2wikimqa", "musique"]
NAMES = ["NarrQA", "Qasper", "MFQA-en", "HotpotQA", "2Wiki", "MuSiQue"]
MULTI = {"hotpotqa", "2wikimqa", "musique"}
PER_TASK, PILOT_PER_TASK, MAX_CTX = 50, 3, 32000
SELECTED_DIGEST = "da1d6696a600be74f48ab70760a344f851119dcd"  # sha1 of the 300 selected ids, sorted, one per line

_STORY = ("You are given a story, which can be either a novel or a movie script, and a question. Answer the question "
          "asconcisely as you can, using a single phrase if possible. Do not provide any explanation.\n\nStory: "
          "{context}\n\nNow, answer the question based on the story asconcisely as you can, using a single phrase if "
          "possible. Do not provide any explanation.\n\nQuestion: {input}\n\nAnswer:")
_ARTICLE = ("You are given a scientific article and a question. Answer the question as concisely as you can, using a "
            "single phrase or sentence if possible. If the question cannot be answered based on the information in "
            "the article, write \"unanswerable\". If the question is a yes/no question, answer \"yes\", \"no\", or "
            "\"unanswerable\". Do not provide any explanation.\n\nArticle: {context}\n\n Answer the question based on "
            "the above article as concisely as you can, using a single phrase or sentence if possible. If the question "
            "cannot be answered based on the information in the article, write \"unanswerable\". If the question is a "
            "yes/no question, answer \"yes\", \"no\", or \"unanswerable\". Do not provide any explanation.\n\n"
            "Question: {input}\n\nAnswer:")
_MFQA = ("Read the following text and answer briefly.\n\n{context}\n\nNow, answer the following question based on the "
         "above text, only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:")
_PASSAGES = ("Answer the question based on the given passages. Only give me the answer and do not output any other "
             "words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given "
             "passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:")
PROMPTS = {"narrativeqa": _STORY, "qasper": _ARTICLE, "multifieldqa_en": _MFQA,
           "hotpotqa": _PASSAGES, "2wikimqa": _PASSAGES, "musique": _PASSAGES}
MAXLEN = {"narrativeqa": 128, "qasper": 128, "multifieldqa_en": 64, "hotpotqa": 32, "2wikimqa": 32, "musique": 32}

# Rows whose question or document a leak check found in Tamis's training text (left out of the clean table).
FLAGGED = set("""
0012658ce252037bf12bb47de21ea785b1ee2731e5bd809f 07dc816717f2e2e35ef0d53c75e5c1985eb54cb342416357
1614ea21f8d039debfc655015f8133d0ef220837804ddf62 168484fbdc83fc2e0c374e1d92ed08edca0c33669cd88a33
17a2b96e126ab914e1179b4794d18513627ade82d5c35554 1842b0ff1882e545a6d41d5caf67bba5312872423fa48e74
2d48bbc2bd6052c5e67824752a9296cbbc26351616cd6d7e 34f9b2c3d79ced580687f9653a6908215f79b1405a918cd0
3b3fcd0ee773501a21c5eb6159746fa29bdc3498329525e5 3b93fd7360b75c5207a3de730296a6a1a968289c27ea1d6c
3f3d64d45cd4761fa7a9da94fbc4c41b27f3a7b856117638 43867169c16323f8898535ee903c8541238c249da965d6f8
4c9131da4fb2a9dbc8dadce39d20bdc302a092b5740c414a 7570a52d69ab93c5f54eba4c45d44a3411650c1e4694760a
76f663a13234c9da9f1d78c72b52d73ab37da0977e0001d8 7a503a81877d3baca86f8d7179209e4899823433ab3326f3
88d89e5b02c860bd1fdac17796e2b6048a6d2b86950c4c12 973ac7fc4eb400348ec30dae56ba4d177d0ade45a3529d3e
a40877e222497d3ff2efbeb1926e20600f8aac947820063c b3f3be2f0b46c0df08868f749519635186e6e22cf054ca79
b5b0eb150f44a4d7641b9adf9267ca0c2492ea46626449b3 c6aff9577f2b48117cc4b4d11e8acfc1ffb55ec48717b69b
c7ad556387e8215bae3f8ccd30ba35e0093218fe48168718 c93a8eb62278ce7c575ba542b2bcd5e610fa15035906463c
d0c52dceef7d3b347e2f4543e601576d4d68324e7c543a6d d17f6335089f3dd922f3d5400e3fc2ad1ca15202f4ac6467
d426a2d42f3dffc8771498ba64ed0e383b91939398e83dce dd97ebb3408847191356780310676099e897a13ba1b1b4d0
debdd11c3c5802df0fbef5055ef8d57888c833e2a230e0b9 e76cb4d216f09e3bab6d769ae770429fe10498e6a2ca9aad
f4aa62dcbb2bac20bc9ef1361ad811d6822f66df83f0930d f755dcbd288905ec07a63f18ddee7ed22103c45e887a091e
f9cfda8abcc78f9e2f492d4f58ee4996430e9a8911e29726
""".split())

# The paper's run (mlx-lm, Apple GPU): per-task QA-F1 x 100, then the six-task mean.
PUBLISHED = {
    "clean": {"full": [23.6, 38.0, 51.1, 52.3, 50.6, 20.9, 39.4], "none": [8.1, 11.4, 21.3, 34.9, 23.5, 6.0, 17.5],
              "tamis@2000t": [19.3, 40.4, 49.1, 53.7, 53.1, 26.4, 40.3],
              "tamis@10x": [22.5, 33.9, 51.8, 54.6, 57.1, 28.2, 41.4]},
    "all": {"full": [25.7, 41.0, 51.2, 52.3, 50.6, 20.9, 40.3], "none": [7.3, 8.0, 25.4, 34.9, 23.5, 6.0, 17.5],
            "tamis@2000t": [22.5, 44.4, 51.6, 53.7, 53.1, 26.4, 41.9],
            "tamis@10x": [26.1, 36.8, 52.4, 54.6, 57.1, 28.2, 42.5]},
}

# ---------------------------------------------------------------- data

def fetch(data_dir):
    if data_dir:
        return data_dir
    root = os.path.expanduser("~/.cache/tamis-eval/longbench")
    out = os.path.join(root, "data")
    if not all(os.path.exists(os.path.join(out, f"{t}.jsonl")) for t in TASKS):
        from huggingface_hub import hf_hub_download
        z = hf_hub_download("zai-org/LongBench", "data.zip", repo_type="dataset", cache_dir=os.path.join(root, "hub"))
        with zipfile.ZipFile(z) as fh:
            for t in TASKS:
                name = f"data/{t}.jsonl"
                os.makedirs(out, exist_ok=True)
                with open(os.path.join(out, f"{t}.jsonl"), "wb") as w:
                    w.write(fh.read(name))
    return out


def hx(s):
    return hashlib.sha1(s.encode()).hexdigest()


def select(data_dir):
    """The paper's 300 rows: per task, the first 50 in sha1("lb-main:" + id) order, after the 3 pilot rows (sha1 of
    "lb-pilot:" + id) are set aside."""
    picks = []
    for t in TASKS:
        rows = [json.loads(line) for line in open(os.path.join(data_dir, f"{t}.jsonl"), encoding="utf-8")]
        pilot = {r["_id"] for r in sorted(rows, key=lambda r: hx("lb-pilot:" + r["_id"]))[:PILOT_PER_TASK]}
        order = sorted((r for r in rows if r["_id"] not in pilot), key=lambda r: hx("lb-main:" + r["_id"]))
        picks += [(t, r) for r in order[:PER_TASK]]
    digest = hx("\n".join(sorted(r["_id"] for _, r in picks)))
    if digest != SELECTED_DIGEST:
        print(f"warning: the selected rows differ from the paper's (digest {digest}); is this the same data.zip?")
    return picks


# Chunking: paragraphs packed up to MAXW words, a longer paragraph cut at sentence ends (else lines, else words), and a
# last chunk under MINTAIL words joined to the one before it (the paper's chunker for long documents).
MAXW, MINTAIL = 250, 60
SENT = re.compile(r"(?<=[.!?])[\"”’)\]]?\s+(?=[A-Z0-9\"“(\[])")
PASSAGE = re.compile(r"(?m)^Passage \d+:[ \t]*\n?")


def _hard_split(piece):
    if len(piece.split()) <= MAXW:
        return [piece]
    out, cur = [], []
    for line in piece.split("\n"):
        if cur and len(" ".join(cur + [line]).split()) > MAXW:
            out.append("\n".join(cur))
            cur = []
        cur.append(line)
    if cur:
        out.append("\n".join(cur))
    res = []
    for x in out:
        ws = x.split(" ")
        while len(" ".join(ws).split()) > MAXW:
            res.append(" ".join(ws[:MAXW]))
            ws = ws[MAXW:]
        res.append(" ".join(ws))
    return [x for x in res if x.strip()]


def _split_long(par):
    sents, out, cur = [y for x in SENT.split(par) for y in _hard_split(x)], [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > MAXW:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    if cur:
        out.append(" ".join(cur))
    return out


def chunk(text):
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u00a0", " ")
    pieces = []
    for x in (x.strip() for x in re.split(r"\n\s*\n", text)):
        if x:
            pieces += _split_long(x) if len(x.split()) > MAXW else [x]
    chunks, cur = [], []
    for x in pieces:
        body = [y for y in cur if not (y.startswith("## ") and "\n" not in y)]
        if len(" ".join(cur + [x]).split()) > MAXW and len(" ".join(body).split()) >= MINTAIL:
            chunks.append("\n".join(cur))
            cur = []
        cur.append(x)
    if cur:
        if chunks and len(" ".join(cur).split()) < MINTAIL and \
                len((chunks[-1] + " " + " ".join(cur)).split()) <= MAXW + MINTAIL:
            chunks[-1] += "\n" + "\n".join(cur)
        else:
            chunks.append("\n".join(cur))
    return chunks


def passages(task, context):
    if task not in MULTI:
        return chunk(context)
    items = []
    for block in PASSAGE.split(context):
        if block.strip():
            title, _, body = block.strip().partition("\n")
            items += [f"{title.strip()}: {c}" if c else title.strip() for c in chunk(body) or [""]]
    return items


def cut_middle(text, tok):
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) <= MAX_CTX:
        return text
    return tok.decode(ids[:MAX_CTX // 2]) + tok.decode(ids[-(MAX_CTX // 2):])


# ---------------------------------------------------------------- run

def kept_passages(arm, question, items, tamis):
    if arm == "full":
        return items, None
    if arm == "none":
        return [], None
    m = re.fullmatch(r"tamis@(\d+)(t|x)", arm)
    if not m:
        raise SystemExit(f"unknown arm {arm!r}: use full, none, tamis@<N>t (tokens) or tamis@<R>x (ratio)")
    n = int(m.group(1))
    out = tamis.compress(question, items, target_tokens=n) if m.group(2) == "t" else tamis.compress(question, items, ratio=n)
    return [p for p in out.passages if p.strip()], out


def report(recs, arms, ids_task):
    for name, keep in (("clean", lambda i: i not in FLAGGED), ("all", lambda i: True)):
        ids = [i for i in ids_task if keep(i)]
        print(f"\n{name} rows: n = {len(ids)}")
        print("| Arm | " + " | ".join(NAMES) + " | 6-task mean | paper |")
        print("|---|" + "---|" * (len(NAMES) + 2))
        for a in arms:
            have = [i for i in ids if (i, a) in recs]
            if len(have) < len(ids):
                print(f"| {a} | {len(have)} of {len(ids)} rows read |")
                continue
            per = [100 * sum(recs[(i, a)]["f1"] for i in ids if ids_task[i] == t) /
                   max(1, sum(ids_task[i] == t for i in ids)) for t in TASKS]
            mean = sum(per) / len(per)
            paper = PUBLISHED[name].get(a)
            print(f"| {a} | " + " | ".join(f"{x:.1f}" for x in per) + f" | **{mean:.1f}** | "
                  + (f"{paper[-1]:.1f}" if paper else "—") + " |")
        tam = [a for a in arms if a.startswith("tamis")]
        for a in tam:
            for b in (x for x in arms if x != a):
                if all((i, a) in recs and (i, b) in recs for i in ids):
                    d = [recs[(i, a)]["f1"] - recs[(i, b)]["f1"] for i in ids]
                    w, l_ = sum(x > 0 for x in d), sum(x < 0 for x in d)
                    print(f"{a} minus {b}: wins {w}, losses {l_}, sign test p = {sign_p(w, l_):.3f}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--arms", default="tamis@2000t,tamis@10x", help="comma list of full, none, tamis@<N>t, tamis@<R>x")
    ap.add_argument("--data", help="folder with LongBench's unpacked <task>.jsonl files (default: download)")
    ap.add_argument("--out", default="longbench_results.jsonl", help="one line per read; reruns resume from it")
    ap.add_argument("--reader", default=READER)
    ap.add_argument("--backend", choices=["mlx", "transformers"], help="default: mlx if installed, else transformers")
    ap.add_argument("--device", help="Tamis and transformers device: cuda, mps or cpu (default: the first available)")
    ap.add_argument("--model", help="Tamis weights: a Hugging Face id or folder (default: the published model)")
    ap.add_argument("--limit", type=int, help="read only the first N rows of each task (a quick check)")
    args = ap.parse_args()
    arms = args.arms.split(",")

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.reader)  # counts, cuts and budgets use the reader's tokenizer
    picks = select(fetch(args.data))
    if args.limit:
        picks = [p for t in TASKS for p in [q for q in picks if q[0] == t][:args.limit]]
    done = load_done(args.out)
    todo = [(t, r) for t, r in picks if any((r["_id"], a) not in done for a in arms)]
    tamis = reader = None
    if any(a.startswith("tamis") for a in arms) and todo:
        from tamis import Tamis
        tamis = Tamis(args.model, device=args.device, tokenizer=tok, fail_open=False)
    if todo:
        reader = Reader(args.reader, backend=args.backend, device=args.device)
    t0 = time.time()
    for n, (task, r) in enumerate(todo, 1):
        items = passages(task, cut_middle(r["context"], tok))
        for a in arms:
            if (r["_id"], a) in done:
                continue
            kept, out = kept_passages(a, r["input"], items, tamis)
            text = PROMPTS[task].format(context="\n\n".join(kept), input=r["input"])
            answer = reader.generate(reader.chat_ids([{"role": "user", "content": text}]), MAXLEN[task])
            rec = {"id": r["_id"], "task": task, "arm": a, "answer": answer, "f1": lb_qa_f1(answer, r["answers"]),
                   "kept_tokens": out.kept_tokens if out else None, "full_tokens": out.full_tokens if out else None}
            append(args.out, rec)
            done[(r["_id"], a)] = rec
        if n % 10 == 0:
            print(f"{n}/{len(todo)} rows ({time.time() - t0:.0f}s)", flush=True)
    report(done, arms, {r["_id"]: t for t, r in picks})


if __name__ == "__main__":
    main()
