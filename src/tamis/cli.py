"""Command line.

    tamis -q QUESTION [-r RATIO | -t TOKENS] [--model M] [--json] [FILE ...]   compress (stdin if no FILE)
    tamis download [MODEL] [--revision R]                                      fetch the weights ahead of time

Each FILE is one passage, in the order given (best first). With no FILE, standard input is read and split into
passages at blank lines. Prints the kept text; --stats adds token counts on standard error; --json prints the whole
result (kept text per passage, source spans, token counts).
"""
import argparse
import json
import os
import re
import sys


def download(argv):
    from .core import resolve_model
    ap = argparse.ArgumentParser(prog="tamis download", description="Fetch the model into the Hugging Face cache.")
    ap.add_argument("model", nargs="?", help="Hugging Face id (default: $TAMIS_MODEL, else the published weights)")
    ap.add_argument("--revision", help="commit, tag or branch (default: the commit this release was tested with, "
                    "for the published weights)")
    a = ap.parse_args(argv)
    model, revision = resolve_model(a.model, a.revision)
    if not model:
        ap.error("no model id given")
    if os.path.isdir(model):
        print(f"{model} is a local folder: nothing to download")
        return 0
    from huggingface_hub import snapshot_download
    print(snapshot_download(model, revision=revision))
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["download"]:
        return download(argv[1:])
    ap = argparse.ArgumentParser(prog="tamis", description="Question-aware, extractive context compression. "
                                 "Also: 'tamis download [MODEL]' fetches the weights ahead of time.")
    ap.add_argument("files", nargs="*", help="passages, one per file (default: standard input, split at blank lines)")
    ap.add_argument("-q", "--question", required=True, help="the question the kept text must answer")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("-r", "--ratio", type=float, default=10.0, help="keep about 1/RATIO of the tokens (default 10)")
    g.add_argument("-t", "--tokens", type=int, help="a token budget instead of a ratio")
    ap.add_argument("--model", help="Hugging Face id or local folder (default: $TAMIS_MODEL, else the published weights)")
    ap.add_argument("--revision", help="Hugging Face commit, tag or branch of the model (default: the commit this "
                    "release was tested with, for the published weights)")
    ap.add_argument("--device", choices=("cuda", "mps", "cpu"), help="default: the fastest one available")
    ap.add_argument("--tokenizer", help="count tokens like your LLM, e.g. gpt-4o or a Hugging Face tokenizer id")
    ap.add_argument("--min-input-tokens", type=int, default=0, metavar="N",
                    help="return inputs of at most N tokens unchanged (default 0: compress everything)")
    ap.add_argument("--min-relevance", type=float, metavar="R",
                    help="print nothing when the input's relevance is under R (0.5 = the model's own 'nothing "
                    "here' point); the relevance is in --json and --stats either way")
    ap.add_argument("--json", action="store_true", help="print the whole result as JSON")
    ap.add_argument("--stats", action="store_true", help="print token counts to standard error")
    a = ap.parse_args(argv)
    if a.files:
        passages = [open(f, encoding="utf-8").read() for f in a.files]
    else:
        passages = [p for p in re.split(r"\n[ \t]*\n", sys.stdin.read()) if p.strip()]
    if not passages:
        ap.error("no passage text")
    from .core import Tamis
    try:
        t = Tamis(a.model, device=a.device, tokenizer=a.tokenizer, revision=a.revision,
                  min_input_tokens=a.min_input_tokens, min_relevance=a.min_relevance)
        out = t.compress(a.question, passages, ratio=a.ratio, target_tokens=a.tokens)
    except (ValueError, OSError) as e:
        ap.error(str(e))
    print(json.dumps(out.to_dict(), ensure_ascii=False, indent=1) if a.json else out.text)
    if a.stats:
        print(f"tokens: {out.full_tokens} -> {out.kept_tokens} (budget {out.budget}, {out.ratio:.1f}x"
              f"{', unchanged: ' + out.skipped if out.skipped else ''}, {out.seconds:.2f} s"
              f"{'' if out.relevance is None else f', relevance {out.relevance:.2f}'})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
