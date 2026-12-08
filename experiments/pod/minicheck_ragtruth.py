"""Bespoke-MiniCheck-7B on the RAGTruth test split, same protocol as the 2026-09 HHEM run.

MiniCheck is sentence-level: each response is split into sentences (same splitter), each sentence is
scored against the full context, and the response score is the minimum support probability.
Balanced accuracy at 0.5 and at the best threshold, overall and per task.
Runs in its own venv (vLLM pins its own torch): /workspace/nyaya/venv-mc.
API per the MiniCheck README (checked 2026-10-14). Licence: research use; commercial needs Bespoke's consent.
"""
import json
import re
import time

import numpy as np
from datasets import load_dataset
from minicheck.minicheck import MiniCheck
from sklearn.metrics import balanced_accuracy_score


def sents(text):
    out = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
    return out or [text]


def main():
    ds = load_dataset("wandb/RAGTruth-processed")["test"]
    docs, claims, owner = [], [], []
    for i, r in enumerate(ds):
        for s in sents(r["output"]):
            docs.append(r["context"])
            claims.append(s)
            owner.append(i)
    print(f"{len(ds)} responses, {len(claims)} sentences", flush=True)

    scorer = MiniCheck(model_name="Bespoke-MiniCheck-7B", enable_prefix_caching=True,
                       cache_dir="/workspace/nyaya/models/minicheck")
    t0 = time.time()
    _, prob, _, _ = scorer.score(docs=docs, claims=claims)
    print(f"scored in {(time.time() - t0) / 60:.1f} min", flush=True)

    support = np.ones(len(ds))
    for o, p in zip(owner, prob):
        support[o] = min(support[o], p)
    halluc_score = 1 - support
    y = np.array([bool(json.loads(r["hallucination_labels"])) for r in ds])
    task = np.array(ds["task_type"])

    def bacc(m, thr):
        return balanced_accuracy_score(y[m], halluc_score[m] >= thr) * 100

    allm = np.ones(len(ds), bool)
    thrs = np.linspace(0.05, 0.95, 91)
    best_thr = max(thrs, key=lambda t: bacc(allm, t))
    res = {"n": int(len(ds)), "bacc_at_0.5": round(bacc(allm, 0.5), 2),
           "best_thr": round(float(best_thr), 2), "bacc_best": round(bacc(allm, best_thr), 2),
           "per_task_at_0.5": {t: round(bacc(task == t, 0.5), 2) for t in np.unique(task)},
           "hhem_ref": {"whole_best": 77.10, "data2txt_whole_0.5": 58.74}}
    json.dump(res, open("/workspace/nyaya/out/minicheck_ragtruth.json", "w"), indent=2)
    np.save("/workspace/nyaya/out/minicheck_ragtruth_scores.npy", halluc_score)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
