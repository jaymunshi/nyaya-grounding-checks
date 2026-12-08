"""Score eval4.jsonl: per arm, judged hallucination rate, Nyāya check failures, and reasoning tokens spent.

Judge: HHEM-2.1-Open consistency of the final answer with its context (hallucinated if score < 0.5). HHEM is a
different model family from the generator, so this is not self-grading; it is still an automatic judge, so a
stratified 100-answer sample is exported for hand labelling.
Nyāya: record checks (numbers / vocabulary / polarity) on Data2txt answers.
Paired bootstrap CIs for each arm's rate minus the `never` arm's rate.
"""
import argparse
import csv
import json
import random

import numpy as np

from hhem_patch import load_hhem
from nyaya_checks import run_row

ARMS = ["never", "always", "selftag", "heads"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/workspace/nyaya/out/eval4.jsonl")
    ap.add_argument("--out", default="/workspace/nyaya/out/eval4_scores.json")
    ap.add_argument("--boot", type=int, default=1000)
    ap.add_argument("--arms", default=",".join(ARMS))
    a = ap.parse_args()
    arms = a.arms.split(",")
    recs = [json.loads(l) for l in open(a.inp)]
    hhem = load_hhem().to("cuda:0")

    hall, nyaya = {}, {}
    for arm in arms:
        scores = []
        for i in range(0, len(recs), 16):
            chunk = recs[i:i + 16]
            scores += [float(s) for s in hhem.predict([(r["context"], r[arm]) for r in chunk])]
        hall[arm] = np.array([s < 0.5 for s in scores])
        nyaya[arm] = np.array([bool(run_row(r["context"], r[arm], ["numbers", "vocabulary", "polarity"]))
                               if r["task"] == "Data2txt" else False for r in recs])
        for r, s in zip(recs, scores):
            r[f"{arm}_hhem"] = s

    rng = np.random.default_rng(7)
    idx = np.arange(len(recs))
    res = {"n": len(recs), "arms": {}}
    for arm in arms:
        tok = np.array([r[f"{arm}_tokens"] for r in recs])
        d = [hall[arm][b].mean() - hall["never"][b].mean() for b in (rng.choice(idx, len(idx)) for _ in range(a.boot))]
        res["arms"][arm] = {
            "hhem_hallucination_rate": round(100 * hall[arm].mean(), 2),
            "delta_vs_never": [round(100 * (hall[arm].mean() - hall["never"].mean()), 2),
                               round(100 * float(np.percentile(d, 2.5)), 2), round(100 * float(np.percentile(d, 97.5)), 2)],
            "nyaya_fail_rate_data2txt": round(100 * nyaya[arm][[r["task"] == "Data2txt" for r in recs]].mean(), 2),
            "mean_tokens": round(float(tok.mean()), 1),
            "per_task_rate": {t: round(100 * hall[arm][[r["task"] == t for r in recs]].mean(), 2)
                              for t in sorted({r["task"] for r in recs})},
        }
    res["triggered"] = {k: round(100 * np.mean([bool(r[f]) for r in recs]), 1) for k, f in
                        (("selftag", "selftag_flag"), ("heads", "heads_flagged"), ("judge", "judge_flag"),
                         ("fusion", "fusion_flagged"),
                         ("fusion_prev", "fusion_prev_flagged")) if f in recs[0]}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))

    # blind hand-label sample: 25 answers per arm, arm hidden, shuffled
    rows = [(arm, r) for arm in arms for r in random.Random(arm).sample(recs, min(25, len(recs)))]
    random.Random(14).shuffle(rows)
    with open(a.out.replace(".json", "_handlabel.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "task", "query", "context", "answer", "hallucinated (Y/N)", "notes"])
        for k, (arm, r) in enumerate(rows):
            w.writerow([k + 1, r["task"], r["query"], r["context"], r[arm], "", ""])
    json.dump([{"id": k + 1, "arm": arm, "rid": r["id"]} for k, (arm, r) in enumerate(rows)],
              open(a.out.replace(".json", "_handlabel_key.json"), "w"))
    print("EVAL4_SCORE_DONE")


if __name__ == "__main__":
    main()
