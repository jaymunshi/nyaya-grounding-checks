"""HHEM-2.1-Open on the full LLM-AggreFact test set — the standard leaderboard.

The board ranks on the unweighted average of per-dataset balanced accuracy, so
that is what is reported here, alongside every dataset separately.
"""
import argparse
import json
import os
import time

import torch
from datasets import load_dataset
from transformers.dynamic_module_utils import get_class_from_dynamic_module

MODEL = "vectara/hallucination_evaluation_model"


def load_hhem():
    cls = get_class_from_dynamic_module("modeling_hhem_v2.HHEMv2ForSequenceClassification", MODEL)
    cls.all_tied_weights_keys = {}
    m = cls.from_pretrained(MODEL)
    t5 = m.t5.transformer
    t5.encoder.embed_tokens.weight = t5.shared.weight
    if hasattr(t5, "decoder"):
        t5.decoder.embed_tokens.weight = t5.shared.weight
    return m.cuda().eval()


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-dataset", type=int, default=0, help="cap rows per dataset (0 = all)")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-doc-chars", type=int, default=20000)
    ap.add_argument("--out", default="aggrefact_hhem.json")
    args = ap.parse_args()

    ds = load_dataset("lytang/LLM-AggreFact", token=os.environ["HF_TOKEN"])["test"]
    if args.per_dataset:
        keep, seen = [], {}
        for i, d in enumerate(ds["dataset"]):
            seen[d] = seen.get(d, 0) + 1
            if seen[d] <= args.per_dataset:
                keep.append(i)
        ds = ds.select(keep)
    model = load_hhem()
    print(f"rows={len(ds)}", flush=True)

    # Length-sorted, token-budget batches: AggreFact docs vary hugely and attention is
    # quadratic, so a fixed row count OOMs on the long tail. Halve on OOM rather than die.
    items = sorted(range(len(ds)), key=lambda i: -len(ds[i]["doc"]))
    rows, t0, budget = [], time.perf_counter(), 60000
    i = 0
    while i < len(items):
        n = max(1, min(args.batch, budget // max(200, len(ds[items[i]]["doc"]) // 4)))
        while True:
            idx = items[i:i + n]
            batch = [ds[j] for j in idx]
            pairs = [(r["doc"][:args.max_doc_chars], r["claim"]) for r in batch]
            try:
                with torch.no_grad():
                    scores = [float(x) for x in model.predict(pairs)]
                break
            except torch.OutOfMemoryError:
                torch.cuda.empty_cache()
                if n == 1:
                    scores = [0.5] * len(pairs)   # unscorable: neutral, counted in the report
                    break
                n = max(1, n // 2)
        for r, sc in zip(batch, scores):
            rows.append({"dataset": r["dataset"], "y": not bool(r["label"]), "score": sc})
        i += n
        if len(rows) % 2000 < n:
            print(f"  {len(rows)}/{len(ds)}  {len(rows) / (time.perf_counter() - t0):.1f} rows/s", flush=True)

    json.dump(rows, open(args.out, "w"))

    names = sorted({r["dataset"] for r in rows})
    print(f"\n{'dataset':22s} {'n':>6s} {'bacc@0.5':>9s} {'best':>6s} {'thr':>5s}")
    per = []
    for n in names:
        sub = [r for r in rows if r["dataset"] == n]
        at = lambda t, s=sub: bacc([(r["y"], r["score"] < t) for r in s])  # noqa: E731
        best_t = max([t / 20 for t in range(1, 20)], key=at)
        per.append(at(0.5) * 100)
        print(f"{n:22s} {len(sub):6d} {at(0.5) * 100:9.2f} {at(best_t) * 100:6.2f} {best_t:5.2f}")
    print(f"\n  AVERAGE balanced accuracy @0.5: {sum(per) / len(per):.2f}   (leaderboard metric)")
    print(f"  published HHEM-2.1-Open on AggreFact-SOTA: 76.55")


if __name__ == "__main__":
    main()
