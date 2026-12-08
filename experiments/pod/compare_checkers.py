"""Prompted 27B checker vs fused head vs HHEM on the Data2txt responses common to both evaluations
(first 150 Data2txt test rows ∩ the head's 600-response test sample). Response-level AUROC."""
import json

import numpy as np
from sklearn.metrics import roc_auc_score

te = np.load("/workspace/nyaya/out/hs_test.npz"); h = np.load("/workspace/nyaya/out/heads_head.npz")
L = str(h["layer"]); x = (te[L].astype(np.float32) - h["mean"]) / h["scale"]
s = 1 / (1 + np.exp(-(x @ h["coef"][0] + h["intercept"][0])))
head = {}
for r, sc in zip(te["rid"], s):
    head[str(r)] = max(head.get(str(r), -1), sc)
v = {str(r["id"]): (r["y"], 1 - r["grounded"]) for r in json.load(open("/workspace/nyaya/out/verify27b_row.json"))}
hh = {str(r["id"]): 1 - r["truncated"] for r in json.load(open("/workspace/nyaya/code/hhem_full.json"))}
common = sorted(set(v) & set(head))
y = np.array([v[i][0] for i in common])
res = {"n_common": len(common), "positives": int(y.sum()),
       "auroc_prompted27b": round(roc_auc_score(y, [v[i][1] for i in common]), 3),
       "auroc_head": round(roc_auc_score(y, [head[i] for i in common]), 3),
       "auroc_hhem": round(roc_auc_score(y, [hh[i] for i in common]), 3),
       "auroc_prompted27b_all150": round(roc_auc_score([v[i][0] for i in v], [v[i][1] for i in v]), 3),
       "auroc_hhem_all150": round(roc_auc_score([v[i][0] for i in v], [hh[i] for i in v]), 3)}
print(json.dumps(res, indent=2)); json.dump(res, open("/workspace/nyaya/out/compare_checkers.json", "w"), indent=2)
