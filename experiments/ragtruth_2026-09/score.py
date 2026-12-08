"""Resumable, serial HHEM scoring on RAGTruth. Safe against the laptop sleeping.

Each row is appended to a JSONL as it finishes, so a run can be killed at any
moment and resumed with the same command — finished ids are skipped.

  python score.py --n 25            # do 25 more rows
  python score.py --report          # scores so far: bacc + failure map
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

from datasets import load_dataset  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hhem_ragtruth.jsonl")


def done_ids(path):
    ids = set()
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            try:
                ids.add(json.loads(line)["id"])
            except Exception:
                pass
    return ids


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def report(path, thr):
    rows = [json.loads(l) for l in open(path, encoding="utf-8")]
    if not rows:
        return print("no rows yet")
    pairs = [(r["y"], r["score"] < thr) for r in rows]
    miss = [r for r in rows if r["y"] and r["score"] >= thr]
    fa = [r for r in rows if not r["y"] and r["score"] < thr]
    print(f"HHEM-2.1-Open on RAGTruth  n={len(rows)}  thr={thr}")
    print(f"  balanced accuracy : {bacc(pairs) * 100:.2f}")
    print(f"  hallucinated rows : {sum(r['y'] for r in rows)}")
    print(f"  missed            : {len(miss)}        false alarms: {len(fa)}")
    for task in sorted({r["task"] for r in rows}):
        sub = [(r["y"], r["score"] < thr) for r in rows if r["task"] == task]
        m = sum(1 for r in rows if r["task"] == task and r["y"] and r["score"] >= thr)
        print(f"    {task:12s} n={len(sub):4d}  bacc={bacc(sub) * 100:5.2f}  missed={m}")
    print(f"  missed by type: contradiction-only={sum(1 for r in miss if r['conflict'] and not r['baseless'])}"
          f"  unsupported-only={sum(1 for r in miss if r['baseless'] and not r['conflict'])}"
          f"  both={sum(1 for r in miss if r['baseless'] and r['conflict'])}")
    best = max(((t / 20, bacc([(r["y"], r["score"] < t / 20) for r in rows])) for t in range(1, 20)), key=lambda x: x[1])
    print(f"  best threshold {best[0]:.2f} -> {best[1] * 100:.2f}")


def score_row(model, context, output, args):
    """HHEM's window is 512 tokens; long sources are scored in overlapping chunks, best chunk wins."""
    if not args.chunk:
        return float(model.predict([(context, output)])[0])
    words = context.split()
    step = max(1, args.chunk_words - args.chunk_overlap)
    chunks = [" ".join(words[s:s + args.chunk_words]) for s in range(0, max(1, len(words)), step)] or [context]
    scores = model.predict([(c, output) for c in chunks])
    return float(max(float(s) for s in scores))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=25, help="rows to score this invocation")
    ap.add_argument("--chunk", action="store_true", help="score long sources in overlapping windows")
    ap.add_argument("--chunk-words", type=int, default=280)
    ap.add_argument("--chunk-overlap", type=int, default=80)
    ap.add_argument("--out", default=None, help="override output file (use a separate one per variant)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()
    out = args.out or OUT
    if args.report:
        return report(out, args.threshold)

    ds = load_dataset("wandb/RAGTruth-processed")["test"]
    have = done_ids(out)
    todo = [i for i in range(len(ds)) if ds[i]["id"] not in have][:args.n]
    if not todo:
        return print(f"all {len(ds)} rows done")

    from hhem_patch import load_hhem
    model = load_hhem()
    t0 = time.perf_counter()
    with open(out, "a", encoding="utf-8") as fh:
        for k, i in enumerate(todo, 1):
            r = ds[i]
            score = score_row(model, r["context"], r["output"], args)
            spans = json.loads(r["hallucination_labels"])
            proc = r["hallucination_labels_processed"]
            fh.write(json.dumps({"id": r["id"], "task": r["task_type"], "y": bool(spans), "score": score,
                                 "n_spans": len(spans), "conflict": int(proc.get("evident_conflict", 0)),
                                 "baseless": int(proc.get("baseless_info", 0)), "output": r["output"][:400]}) + "\n")
            fh.flush()
            if k % 5 == 0:
                print(f"  {k}/{len(todo)}  {k / (time.perf_counter() - t0):.2f} rows/s", flush=True)
    print(f"done {len(todo)} rows, total {len(have) + len(todo)}/{len(ds)}")


if __name__ == "__main__":
    main()
