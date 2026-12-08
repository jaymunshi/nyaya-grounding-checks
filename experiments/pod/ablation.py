"""Ablation of the deterministic Nyāya checks on the full RAGTruth test split, alone and with HHEM-2.1.

CPU only. Data2txt uses the 2026-09 record checks (nyaya_checks.py: numbers = anumāna, vocabulary = pratyakṣa,
polarity = upamāna). QA and Summary have free-text sources, so they get the text forms of the same two checks:
  numbers (anumāna): every number in the response must occur in the source (small rhetorical numbers excepted)
  names (pratyakṣa): every multi-word capitalised name in the response must occur in the source
A row is flagged if any enabled check fires (OR with HHEM < threshold in combined arms).
Reports balanced accuracy, precision, recall and false-alarm rate (FP / non-hallucinated) with 95% bootstrap CIs.
"""
import argparse
import json
import re

import numpy as np
from datasets import load_dataset

from nyaya_checks import run_row

SAFE = {"1", "2", "3", "4", "5", "one", "two", "three", "first", "second"}
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
NAME = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:of|de|van|von|al|bin|the)?\s*[A-Z][a-z]+)+)\b")


def norm(n):
    n = n.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def text_numbers(src, out):
    have = {norm(x) for x in NUM.findall(src)}
    return [x for x in NUM.findall(out) if norm(x) not in have and norm(x) not in SAFE]


def text_names(src, out):
    s = src.lower()
    return [m for m in NAME.findall(out) if m.lower() not in s]


def fire(row, check):
    if row["task_type"] == "Data2txt":
        return bool(run_row(row["context"], row["output"], [check]))
    if check == "numbers":
        return bool(text_numbers(row["context"], row["output"]))
    if check in ("vocabulary", "names"):
        return bool(text_names(row["context"], row["output"]))
    return False  # polarity only exists for structured records


def metrics(y, p):
    tp = (y & p).sum(); fp = (~y & p).sum(); fn = (y & ~p).sum(); tn = (~y & ~p).sum()
    rec = tp / max(1, tp + fn); spec = tn / max(1, tn + fp)
    return {"bacc": 50 * (rec + spec), "precision": 100 * tp / max(1, tp + fp), "recall": 100 * rec,
            "false_alarm": 100 * fp / max(1, fp + tn)}


def with_ci(y, p, n_boot, rng):
    point = metrics(y, p)
    boots = {k: [] for k in point}
    idx = np.arange(len(y))
    for _ in range(n_boot):
        b = rng.choice(idx, len(idx))
        for k, v in metrics(y[b], p[b]).items():
            boots[k].append(v)
    return {k: [round(point[k], 2), round(float(np.percentile(boots[k], 2.5)), 2),
                round(float(np.percentile(boots[k], 97.5)), 2)] for k in point}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hhem", default="hhem_full.json")
    ap.add_argument("--thr", type=float, default=0.5)
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--out", default="ablation.json")
    a = ap.parse_args()

    ds = load_dataset("wandb/RAGTruth-processed")["test"]
    hhem = {r["id"]: r["truncated"] for r in json.load(open(a.hhem))}
    checks = ["numbers", "vocabulary", "polarity"]
    rows = []
    for r in ds:
        rows.append({"task": r["task_type"], "y": bool(json.loads(r["hallucination_labels"])),
                     "hhem": hhem[str(r["id"])] < a.thr, **{c: fire(r, c) for c in checks}})
    y = np.array([r["y"] for r in rows])
    task = np.array([r["task"] for r in rows])
    col = {k: np.array([r[k] for r in rows]) for k in ["hhem"] + checks}
    allc = col["numbers"] | col["vocabulary"] | col["polarity"]
    arms = {"hhem": col["hhem"], **{c: col[c] for c in checks}, "all_checks": allc,
            **{f"hhem+{c}": col["hhem"] | col[c] for c in checks}, "hhem+all_checks": col["hhem"] | allc}

    rng = np.random.default_rng(7)
    res = {"hhem_thr": a.thr, "n": int(len(y)), "base_rate": round(100 * y.mean(), 2), "tasks": {}}
    for t in ["ALL"] + sorted(set(task)):
        m = np.ones(len(y), bool) if t == "ALL" else task == t
        res["tasks"][t] = {"n": int(m.sum()), "base_rate": round(100 * y[m].mean(), 2),
                           "arms": {k: with_ci(y[m], v[m], a.boot, rng) for k, v in arms.items()}}
        # paired bootstrap: same resample for HHEM and the combined arm, CI of the bacc difference
        yy, idx = y[m], np.arange(m.sum())
        diffs = {}
        for k in [k for k in arms if k.startswith("hhem+")]:
            d = []
            for _ in range(a.boot):
                b = rng.choice(idx, len(idx))
                d.append(metrics(yy[b], arms[k][m][b])["bacc"] - metrics(yy[b], arms["hhem"][m][b])["bacc"])
            pt = metrics(yy, arms[k][m])["bacc"] - metrics(yy, arms["hhem"][m])["bacc"]
            diffs[k] = [round(pt, 2), round(float(np.percentile(d, 2.5)), 2), round(float(np.percentile(d, 97.5)), 2)]
        res["tasks"][t]["delta_vs_hhem"] = diffs
        print(f"  delta vs HHEM [point, lo, hi]: {diffs}")
        print(f"\n== {t} (n={m.sum()}, base {100 * y[m].mean():.1f}%)  [point, lo, hi]")
        for k, v in res["tasks"][t]["arms"].items():
            print(f"  {k:22s} bacc {v['bacc']}  prec {v['precision'][0]}  rec {v['recall'][0]}  FA {v['false_alarm'][0]}")
    json.dump(res, open(a.out, "w"), indent=2)
    print("ABLATION_DONE", a.out)


if __name__ == "__main__":
    main()
