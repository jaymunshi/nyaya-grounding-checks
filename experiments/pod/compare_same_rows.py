"""Heads vs HHEM-2.1 on the identical 600 test responses: response-level AUROC (threshold-free), balanced accuracy at
fixed thresholds (head: train-chosen; HHEM: 0.5) and at each method's oracle threshold, per task, plus a paired
bootstrap CI for the AUROC difference."""
import json
import sys

import numpy as np
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

tag = sys.argv[1] if len(sys.argv) > 1 else ""   # "" = 27B, "17" = Qwen3-1.7B
te = np.load(f"/workspace/nyaya/out/hs{tag}_test.npz")
h = np.load(f"/workspace/nyaya/out/heads{tag}_head.npz")
L = str(h["layer"])
x = (te[L].astype(np.float32) - h["mean"]) / h["scale"]
s = 1 / (1 + np.exp(-(x @ h["coef"][0] + h["intercept"][0])))
agg = {}
for r, sc, y, t in zip(te["rid"], s, te["y_resp"], te["task"]):
    m = agg.get(str(r), (-1, y, t))
    agg[str(r)] = (max(m[0], sc), y, t)
hh = {str(r["id"]): r["truncated"] for r in json.load(open("/workspace/nyaya/code/hhem_full.json"))}
ids = sorted(agg)
head = np.array([agg[i][0] for i in ids]); y = np.array([bool(agg[i][1]) for i in ids])
task = np.array([agg[i][2] for i in ids]); hhem = 1 - np.array([hh[i] for i in ids])   # higher = more hallucinated


def oracle(sc, yy):
    return max(balanced_accuracy_score(yy, sc >= t) for t in np.quantile(sc, np.linspace(0.02, 0.98, 97)))


res = {"n_responses": len(ids), "base_rate": round(100 * y.mean(), 2), "by_task": {}}
for t in ["ALL"] + sorted(set(task)):
    m = np.ones(len(ids), bool) if t == "ALL" else task == t
    res["by_task"][t] = {
        "head_auroc": round(roc_auc_score(y[m], head[m]), 3), "hhem_auroc": round(roc_auc_score(y[m], hhem[m]), 3),
        "head_bacc_train_thr": round(100 * balanced_accuracy_score(y[m], head[m] >= float(h["thr"])), 2),
        "hhem_bacc_0.5": round(100 * balanced_accuracy_score(y[m], hhem[m] >= 0.5), 2),
        "head_bacc_oracle": round(100 * oracle(head[m], y[m]), 2), "hhem_bacc_oracle": round(100 * oracle(hhem[m], y[m]), 2)}
rng = np.random.default_rng(7); d = []
for _ in range(1000):
    b = rng.choice(len(ids), len(ids))
    if len(set(y[b])) == 2:
        d.append(roc_auc_score(y[b], head[b]) - roc_auc_score(y[b], hhem[b]))
res["auroc_delta_head_minus_hhem"] = [round(float(roc_auc_score(y, head) - roc_auc_score(y, hhem)), 3),
                                      round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)]
json.dump(res, open(f"/workspace/nyaya/out/compare_same_rows{tag}.json", "w"), indent=2)
print(json.dumps(res, indent=2))
