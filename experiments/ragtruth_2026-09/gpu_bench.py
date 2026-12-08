"""HHEM-2.1-Open on the full RAGTruth test set, GPU, both context modes.

truncated : source fed as-is (HHEM's 512-token window cuts long sources)
chunked   : source split into overlapping word windows, best-scoring window wins

Prints balanced accuracy (the LLM-AggreFact measure) plus the failure map:
what it misses, by task and by hallucination type.
"""
import argparse
import re
import json
import time

import torch
from datasets import load_dataset
from transformers.dynamic_module_utils import get_class_from_dynamic_module

MODEL = "vectara/hallucination_evaluation_model"


def load_hhem(device):
    cls = get_class_from_dynamic_module("modeling_hhem_v2.HHEMv2ForSequenceClassification", MODEL)
    cls.all_tied_weights_keys = {}
    m = cls.from_pretrained(MODEL)
    t5 = m.t5.transformer
    t5.encoder.embed_tokens.weight = t5.shared.weight       # re-tie after disabling the tied-weight bookkeeping
    if hasattr(t5, "decoder"):
        t5.decoder.embed_tokens.weight = t5.shared.weight
    return m.to(device).eval()


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def windows(text, size, overlap):
    w = text.split()
    if len(w) <= size:
        return [text]
    step = max(1, size - overlap)
    return [" ".join(w[s:s + size]) for s in range(0, len(w), step)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--chunk-words", type=int, default=280)
    ap.add_argument("--chunk-overlap", type=int, default=80)
    ap.add_argument("--out", default="hhem_full.json")
    args = ap.parse_args()

    ds = load_dataset("wandb/RAGTruth-processed")["test"]
    if args.limit:
        ds = ds.select(range(args.limit))
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = load_hhem(dev)
    print(f"device={dev}  rows={len(ds)}", flush=True)

    rows = [{"id": r["id"], "task": r["task_type"], "y": bool(json.loads(r["hallucination_labels"])),
             "conflict": int(r["hallucination_labels_processed"].get("evident_conflict", 0)),
             "baseless": int(r["hallucination_labels_processed"].get("baseless_info", 0)),
             "output": r["output"]} for r in ds]

    # truncated: one pair per row
    t0 = time.perf_counter()
    pairs = [(r["context"], r["output"]) for r in ds]
    trunc = []
    with torch.no_grad():
        for i in range(0, len(pairs), args.batch):
            trunc += [float(s) for s in model.predict(pairs[i:i + args.batch])]
    print(f"truncated pass: {time.perf_counter() - t0:.1f}s", flush=True)

    # chunked: each response sentence against each source window.
    # A sentence is grounded if its best window supports it; the row scores as its worst sentence.
    t0 = time.perf_counter()
    flat, owner = [], []
    for j, r in enumerate(ds):
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["output"]) if len(s.strip()) > 15] or [r["output"]]
        for si, sent in enumerate(sents):
            for w in windows(r["context"], args.chunk_words, args.chunk_overlap):
                flat.append((w, sent))
                owner.append((j, si))
    per_sent = {}
    with torch.no_grad():
        for i in range(0, len(flat), args.batch):
            for k, s in enumerate([float(s) for s in model.predict(flat[i:i + args.batch])]):
                key = owner[i + k]
                per_sent[key] = max(per_sent.get(key, 0.0), s)
    best = [1.0] * len(rows)
    for (j, _si), s in per_sent.items():
        best[j] = min(best[j], s)
    print(f"chunked pass:   {time.perf_counter() - t0:.1f}s  ({len(flat)} sentence-window pairs)", flush=True)

    for r, a, b in zip(rows, trunc, best):
        r["truncated"], r["chunked"] = a, b
    json.dump(rows, open(args.out, "w"))

    for mode in ("truncated", "chunked"):
        thrs = [t / 20 for t in range(1, 20)]
        scored = [(r["y"], r[mode]) for r in rows]
        at = lambda t: bacc([(y, s < t) for y, s in scored])  # noqa: E731
        best_t = max(thrs, key=at)
        print(f"\n=== {mode}  n={len(rows)}")
        print(f"  bacc@0.5 : {at(0.5) * 100:.2f}        best thr {best_t:.2f} -> {at(best_t) * 100:.2f}")
        miss = [r for r in rows if r["y"] and r[mode] >= 0.5]
        fa = [r for r in rows if not r["y"] and r[mode] < 0.5]
        print(f"  missed   : {len(miss)}    false alarms: {len(fa)}    hallucinated: {sum(r['y'] for r in rows)}")
        for task in sorted({r["task"] for r in rows}):
            sub = [(r["y"], r[mode] < 0.5) for r in rows if r["task"] == task]
            m = sum(1 for r in rows if r["task"] == task and r["y"] and r[mode] >= 0.5)
            print(f"    {task:12s} n={len(sub):5d}  bacc={bacc(sub) * 100:5.2f}  missed={m}")
        print(f"  missed by type: contradiction-only={sum(1 for r in miss if r['conflict'] and not r['baseless'])}"
              f"  unsupported-only={sum(1 for r in miss if r['baseless'] and not r['conflict'])}"
              f"  both={sum(1 for r in miss if r['baseless'] and r['conflict'])}")


if __name__ == "__main__":
    main()
