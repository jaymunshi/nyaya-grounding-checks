"""All checkers on the head's 600 test responses: response-level AUROC overall and per task, and paired bootstrap
AUROC difference vs the fused head. Uses whatever score files exist (head, HHEM, MiniCheck, prompted 27B, Kev-27B).
Higher score = more likely hallucinated for every checker. CPU only."""
import json
import os

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

O = "/workspace/nyaya/out"
te = np.load(f"{O}/hs_test.npz"); h = np.load(f"{O}/heads_head.npz")
L = str(h["layer"]); x = (te[L].astype(np.float32) - h["mean"]) / h["scale"]
s = 1 / (1 + np.exp(-(x @ h["coef"][0] + h["intercept"][0])))
scores = {"head": {}}
for r, sc in zip(te["rid"], s):
    scores["head"][str(r)] = max(scores["head"].get(str(r), -1), float(sc))
ids = sorted(scores["head"])

ds = load_dataset("wandb/RAGTruth-processed")["test"]
y = {str(r["id"]): bool(json.loads(r["hallucination_labels"])) for r in ds}
task = {str(r["id"]): r["task_type"] for r in ds}
scores["hhem"] = {str(r["id"]): 1 - r["truncated"] for r in json.load(open("/workspace/nyaya/code/hhem_full.json"))}
if os.path.exists(f"{O}/minicheck_ragtruth_scores.npy"):  # hallucination score (1 - min sentence support) per response, split order
    mc = np.load(f"{O}/minicheck_ragtruth_scores.npy")
    scores["minicheck"] = {str(r["id"]): float(v) for r, v in zip(ds, mc)}
for name, f in (("prompted27b", "verify600.json"), ("prompted27b_generic", "verify600_generic.json"),
                ("kev27b", "kev600.json")):
    if os.path.exists(f"{O}/{f}"):
        scores[name] = {o["id"]: o["p_halluc"] for o in json.load(open(f"{O}/{f}"))}

Y = np.array([y[i] for i in ids]); T = np.array([task[i] for i in ids])
S = {k: np.array([v[i] for i in ids]) for k, v in scores.items() if all(i in v for i in ids)}
rng = np.random.default_rng(7)
boots = [rng.choice(len(ids), len(ids)) for _ in range(1000)]
res = {"n": len(ids), "positives": int(Y.sum()), "checkers": {}}
for k, v in S.items():
    d = [roc_auc_score(Y[b], v[b]) - roc_auc_score(Y[b], S["head"][b]) for b in boots] if k != "head" else None
    res["checkers"][k] = {"auroc": round(float(roc_auc_score(Y, v)), 3),
                          **{t: round(float(roc_auc_score(Y[T == t], v[T == t])), 3) for t in sorted(set(T))},
                          **({"minus_head": [round(float(roc_auc_score(Y, v) - roc_auc_score(Y, S["head"])), 3),
                                             round(float(np.percentile(d, 2.5)), 3),
                                             round(float(np.percentile(d, 97.5)), 3)]} if d else {})}
json.dump(res, open(f"{O}/checkers600.json", "w"), indent=2)
print(json.dumps(res, indent=2))
