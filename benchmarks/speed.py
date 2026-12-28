"""Time Tamis on your machine: model load, then compress() at several input sizes.

    python benchmarks/speed.py --model /path/to/model                 # or a Hugging Face id; default $TAMIS_MODEL
    python benchmarks/speed.py --model ... --device cpu --threads 8 --sizes 1000,4000,8000,16000 --out speed.json

The inputs are made-up English passages (fixed seed, about 400 tokens each) and one question, sized with the model's
own tokenizer, so runs on different machines time the same text. For each size it reports the first call and the
median and fastest of --repeats warm calls, split into scoring (the model) and selection (CPU). It also reports the
time to import torch and transformers, the time to load the weights, the peak memory of the process, and the machine
(OS, CPU, GPU, device, threads, library versions). Nothing is sent anywhere.
"""
import argparse
import json
import os
import platform
import random
import resource
import statistics
import subprocess
import sys
import time

QUESTION = "Which harbour did the survey ship reach after the storm, and how many crew members were aboard?"
_NOUNS = ["survey ship", "harbour", "committee", "storm", "lighthouse", "archive", "bridge", "river", "festival",
          "library", "railway", "orchard", "museum", "observatory", "council", "market", "garden", "mill", "school",
          "expedition", "crew", "captain", "engineer", "report", "map", "census", "museum guide", "ferry"]
_VERBS = ["reached", "described", "repaired", "opened", "recorded", "funded", "crossed", "closed", "measured", "moved",
          "rebuilt", "reported", "visited", "studied", "named", "listed", "replaced", "joined", "left", "found"]
_ADJS = ["northern", "old", "small", "new", "eastern", "coastal", "wooden", "public", "local", "central", "quiet",
         "busy", "narrow", "large", "western", "early", "late", "main", "upper", "lower"]
_PLACES = ["Port Elm", "Calder Bay", "Northwick", "Ashford Sound", "Linden Cove", "Marlow Point", "Fenby", "Westerholt",
           "Saltmere", "Brindle Isle", "Harrowgate Quay", "Oakhaven"]


def _sentence(rng):
    n, v, a, p = rng.choice(_NOUNS), rng.choice(_VERBS), rng.choice(_ADJS), rng.choice(_PLACES)
    forms = [
        f"The {a} {n} {v} {p} in {rng.randint(1890, 2024)}.",
        f"According to the {rng.choice(_NOUNS)}, {rng.randint(2, 90)} people {v} the {a} {n} near {p}.",
        f"In {p}, the {n} was {v} after the {a} {rng.choice(_NOUNS)} asked for it.",
        f"Records show that the {a} {n} of {p} {v} {rng.randint(2, 400)} visitors that year.",
        f"Later, the {n} {v} the {a} {rng.choice(_NOUNS)}, which {rng.choice(_VERBS)} {p} by {rng.randint(1900, 2024)}.",
    ]
    return rng.choice(forms)


def make_passages(count, total_tokens, seed=0, passage_tokens=400):
    """Made-up passages until the total reaches total_tokens (counted with `count`). One passage holds the answer."""
    rng = random.Random(seed)
    passages, used = [], 0
    while used < total_tokens:
        title = f"{rng.choice(_PLACES)} {rng.choice(['history', 'notes', 'report', 'records', 'survey'])}"
        sents, n = [], 0
        while n < min(passage_tokens, total_tokens - used):
            s = _sentence(rng)
            sents.append(s)
            n += count(s)
        passages.append({"title": title, "text": " ".join(sents)})
        used += n + count(title)
    k = len(passages) // 2  # the answer, in the middle passage
    passages[k]["text"] += (" After the storm, the survey ship reached Calder Bay with 23 crew members aboard,"
                            " two days later than planned.")
    return passages


def machine():
    info = {"os": f"{platform.system()} {platform.release()}", "machine": platform.machine(),
            "python": platform.python_version(), "cpu": platform.processor() or platform.machine(),
            "cpu_count": os.cpu_count()}
    try:
        if sys.platform == "darwin":
            info["cpu"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True,
                                         timeout=5).stdout.strip() or info["cpu"]
        elif sys.platform.startswith("linux"):
            with open("/proc/cpuinfo") as fh:
                info["cpu"] = next((l.split(":", 1)[1].strip() for l in fh if l.startswith("model name")), info["cpu"])
    except Exception:  # noqa: BLE001 - best effort only
        pass
    return info


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2 ** 20 if sys.platform == "darwin" else r / 2 ** 10  # bytes on macOS, kilobytes on Linux


def time_sizes(tamis, sizes, repeats, ratio, seed=0):
    """Rows of timings, one per input size. tamis: a loaded Tamis."""
    rows = []
    for size in sizes:
        passages = make_passages(tamis.count, size, seed=seed)
        runs = []
        for i in range(repeats + 1):  # the first call is reported apart from the warm ones
            r = tamis.compress(QUESTION, passages, ratio=ratio)
            if r.skipped:
                raise RuntimeError(f"compress skipped the input ({r.skipped}); nothing was timed")
            runs.append((r.seconds, r.meta.get("score_seconds", float("nan")), r.meta.get("select_seconds", float("nan"))))
        warm = runs[1:]
        rows.append({"input_tokens": r.full_tokens, "output_tokens": r.kept_tokens, "chunks": r.meta.get("chunks"),
                     "first_s": runs[0][0], "median_s": statistics.median(x[0] for x in warm),
                     "min_s": min(x[0] for x in warm), "median_score_s": statistics.median(x[1] for x in warm),
                     "median_select_s": statistics.median(x[2] for x in warm), "repeats": repeats})
    return rows


def table(rows):
    out = ["| input tokens | first call (s) | median (s) | fastest (s) | scoring (s) | selection (s) |",
           "|---|---|---|---|---|---|"]
    for r in rows:
        out.append(f"| {r['input_tokens']:,} | {r['first_s']:.3f} | {r['median_s']:.3f} | {r['min_s']:.3f} | "
                   f"{r['median_score_s']:.3f} | {r['median_select_s']:.3f} |")
    return "\n".join(out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", default=None, help="model folder or Hugging Face id (default: $TAMIS_MODEL)")
    ap.add_argument("--revision", default=None, help="Hugging Face commit, tag or branch")
    ap.add_argument("--device", default=None, help="cpu, cuda or mps (default: the first one available)")
    ap.add_argument("--threads", type=int, default=None, help="torch CPU threads (default: torch's choice)")
    ap.add_argument("--sizes", default="1000,4000,8000,16000", help="input sizes in tokens, comma-separated")
    ap.add_argument("--repeats", type=int, default=5, help="warm calls per size (after one first call)")
    ap.add_argument("--ratio", type=float, default=10.0)
    ap.add_argument("--out", default=None, help="also write the results as JSON to this file")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    import torch
    import transformers
    import_s = time.perf_counter() - t0
    if a.threads:
        torch.set_num_threads(a.threads)
    from tamis import Tamis, __version__
    t1 = time.perf_counter()
    tamis = Tamis(a.model, device=a.device, revision=a.revision)
    load_s = time.perf_counter() - t1
    dev = str(tamis.encoder.device)
    rows = time_sizes(tamis, [int(x) for x in a.sizes.split(",")], a.repeats, a.ratio)
    info = {**machine(), "device": dev, "torch_threads": torch.get_num_threads(), "torch": torch.__version__,
            "transformers": transformers.__version__, "tamis": __version__, "model": a.model or os.environ.get("TAMIS_MODEL"),
            "revision": a.revision, "ratio": a.ratio, "import_s": round(import_s, 3), "load_s": round(load_s, 3),
            "peak_rss_mb": round(peak_rss_mb())}
    if dev.startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(0)
        info["peak_gpu_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
    print(f"Tamis {__version__} on {info['cpu']} ({info['os']}), device {dev}, {info['torch_threads']} torch threads")
    print(f"import torch + transformers {import_s:.2f} s, load the weights {load_s:.2f} s, peak memory "
          f"{info['peak_rss_mb']} MB, ratio {a.ratio:g}x")
    print()
    print(table(rows))
    if a.out:
        with open(a.out, "w") as fh:
            json.dump({"machine": info, "rows": rows}, fh, indent=1)
        print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()
