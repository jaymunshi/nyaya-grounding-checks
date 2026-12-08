"""Decomposition ablation: does the unit of judgement matter more than the model?

Same checker (HHEM-2.1-Open), same source, three units:
  whole     the entire response judged at once
  sentence  each sentence judged, row = worst sentence
  clause    each clause judged (sentences split on ; : and/but/while/which), row = worst clause

If balanced accuracy climbs with granularity, structure is doing the work.
"""
import argparse
import json
import re
import time

import torch
from datasets import load_dataset
from transformers.dynamic_module_utils import get_class_from_dynamic_module

MODEL = "vectara/hallucination_evaluation_model"
SPLIT_CLAUSE = re.compile(r"\s*(?:;|:|\s+(?:and|but|while|which|although|however|though)\s+)")


def load_hhem():
    cls = get_class_from_dynamic_module("modeling_hhem_v2.HHEMv2ForSequenceClassification", MODEL)
    cls.all_tied_weights_keys = {}
    m = cls.from_pretrained(MODEL)
    t5 = m.t5.transformer
    t5.encoder.embed_tokens.weight = t5.shared.weight
    if hasattr(t5, "decoder"):
        t5.decoder.embed_tokens.weight = t5.shared.weight
    return m.cuda().eval()


def units(text, level):
    if level == "whole":
        return [text]
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15] or [text]
    if level == "sentence":
        return sents
    out = []
    for s in sents:
        out += [c.strip() for c in SPLIT_CLAUSE.split(s) if len(c.strip()) > 15]
    return out or sents


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-task", type=int, default=300)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-source-chars", type=int, default=12000)
    ap.add_argument("--out", default="decompose.json")
    args = ap.parse_args()

    full = load_dataset("wandb/RAGTruth-processed")["test"]
    ds = []
    for task in ("QA", "Summary", "Data2txt"):
        ds += [r for r in full if r["task_type"] == task][:args.per_task]
    model = load_hhem()
    print(f"rows={len(ds)}", flush=True)

    rows = [{"id": r["id"], "task": r["task_type"], "y": bool(json.loads(r["hallucination_labels"]))} for r in ds]
    for level in ("whole", "sentence", "clause"):
        t0 = time.perf_counter()
        flat, owner = [], []
        for j, r in enumerate(ds):
            for u in units(r["output"], level):
                flat.append((r["context"][:args.max_source_chars], u))
                owner.append(j)
        worst = [1.0] * len(rows)
        with torch.no_grad():
            for i in range(0, len(flat), args.batch):
                for k, s in enumerate([float(x) for x in model.predict(flat[i:i + args.batch])]):
                    j = owner[i + k]
                    worst[j] = min(worst[j], s)
        for r, s in zip(rows, worst):
            r[level] = s
        print(f"{level:9s} {len(flat):6d} units  {time.perf_counter() - t0:6.1f}s", flush=True)

    json.dump(rows, open(args.out, "w"))
    print(f"\n{'unit':10s} {'overall':>8s} {'QA':>8s} {'Summary':>8s} {'Data2txt':>9s}")
    for level in ("whole", "sentence", "clause"):
        best = max([t / 20 for t in range(1, 20)],
                   key=lambda t: bacc([(r["y"], r[level] < t) for r in rows]))
        cells = []
        for task in ("QA", "Summary", "Data2txt"):
            sub = [(r["y"], r[level] < best) for r in rows if r["task"] == task]
            cells.append(bacc(sub) * 100)
        overall = bacc([(r["y"], r[level] < best) for r in rows]) * 100
        print(f"{level:10s} {overall:8.2f} {cells[0]:8.2f} {cells[1]:8.2f} {cells[2]:9.2f}   (best thr {best:.2f})")


if __name__ == "__main__":
    main()
