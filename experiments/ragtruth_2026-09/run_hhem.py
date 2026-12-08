"""Baseline: HHEM-2.1-Open on RAGTruth (response level), CPU, gentle on the laptop.

Label: a response is hallucinated if it carries any annotated span.
Metric: balanced accuracy (the LLM-AggreFact measure), plus a failure map —
which rows HHEM gets wrong, by task type and by hallucination type
(evident_conflict = contradicts the source, baseless_info = unsupported addition).

Writes per-row scores so the misses can be inspected directly.
"""
import argparse
import json
import os
import time

os.environ.setdefault("OMP_NUM_THREADS", "4")
import torch

torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"]))

from datasets import load_dataset  # noqa: E402
from hhem_patch import load_hhem  # noqa: E402


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--limit", type=int, default=500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ds = load_dataset("wandb/RAGTruth-processed")["test"]
    end = min(len(ds), args.start + args.limit)
    ds = ds.select(range(args.start, end))
    model = load_hhem()

    rows, t0 = [], time.perf_counter()
    for i in range(0, len(ds), args.batch):
        b = ds[i:i + args.batch]
        scores = model.predict(list(zip(b["context"], b["output"])))
        for out, task, labels, proc, s in zip(b["output"], b["task_type"], b["hallucination_labels"],
                                              b["hallucination_labels_processed"], scores):
            spans = json.loads(labels)
            rows.append({"task": task, "y": bool(spans), "score": float(s), "n_spans": len(spans),
                         "conflict": int(proc.get("evident_conflict", 0)), "baseless": int(proc.get("baseless_info", 0)),
                         "output": out[:400]})
        if (i // args.batch) % 10 == 0:
            print(f"  {len(rows)}/{len(ds)}  {len(rows) / (time.perf_counter() - t0):.1f} rows/s", flush=True)

    pairs = [(r["y"], r["score"] < args.threshold) for r in rows]
    print(f"\nHHEM-2.1-Open  RAGTruth[{args.start}:{end}]  n={len(rows)}  thr={args.threshold}")
    print(f"  balanced accuracy : {bacc(pairs) * 100:.2f}")
    print(f"  hallucinated      : {sum(r['y'] for r in rows)}/{len(rows)}")
    miss = [r for r in rows if r["y"] and r["score"] >= args.threshold]      # missed a real hallucination
    false_alarm = [r for r in rows if not r["y"] and r["score"] < args.threshold]
    print(f"  missed (false neg): {len(miss)}   false alarms: {len(false_alarm)}")
    for task in sorted({r["task"] for r in rows}):
        sub = [(r["y"], r["score"] < args.threshold) for r in rows if r["task"] == task]
        m = sum(1 for r in rows if r["task"] == task and r["y"] and r["score"] >= args.threshold)
        print(f"    {task:12s} n={len(sub):4d}  bacc={bacc(sub) * 100:5.2f}  missed={m}")
    print("  missed by type:  contradiction-only="
          f"{sum(1 for r in miss if r['conflict'] and not r['baseless'])}"
          f"  unsupported-only={sum(1 for r in miss if r['baseless'] and not r['conflict'])}"
          f"  both={sum(1 for r in miss if r['baseless'] and r['conflict'])}")
    json.dump(rows, open(args.out, "w"))
    print(f"  wrote {args.out}")


if __name__ == "__main__":
    main()
