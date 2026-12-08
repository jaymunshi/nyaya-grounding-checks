"""Seed stability of the fused head: refit the chosen setting (layer, C from heads.json) on 5 random 80% subsets of the
training responses and report test sentence AUROC and response AUROC (worst sentence) for each. CPU only."""
import json
import sys

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler

W = "/workspace/nyaya/out"
pref = sys.argv[1] if len(sys.argv) > 1 else ""   # "" = 27B, "17" = Qwen3-1.7B
cfg = json.load(open(f"{W}/heads{pref}.json"))
L, C = cfg["layer"], cfg["C"]
tr, te = np.load(f"{W}/hs{pref}_train.npz"), np.load(f"{W}/hs{pref}_test.npz")
Xte = te[L].astype(np.float32)
rids = np.unique(tr["rid"])
out = []
for seed in range(5):
    keep = set(np.random.default_rng(seed).choice(rids, int(0.8 * len(rids)), replace=False))
    m = np.array([r in keep for r in tr["rid"]])
    X = tr[L][m].astype(np.float32)
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced").fit(sc.transform(X), tr["y"][m])
    s = clf.predict_proba(sc.transform(Xte))[:, 1]
    worst, lab = {}, {}
    for r, v, y in zip(te["rid"], s, te["y_resp"]):
        worst[r] = max(worst.get(r, 0), v); lab[r] = y
    keys = sorted(worst)
    out.append({"seed": seed, "sentence_auroc": round(float(roc_auc_score(te["y"], s)), 4),
                "response_auroc": round(float(roc_auc_score([lab[k] for k in keys], [worst[k] for k in keys])), 4)})
    print(out[-1], flush=True)
summ = {k: {"mean": round(float(np.mean([o[k] for o in out])), 4), "sd": round(float(np.std([o[k] for o in out], ddof=1)), 4)}
        for k in ("sentence_auroc", "response_auroc")}
json.dump({"layer": L, "C": C, "runs": out, "summary": summ}, open(f"{W}/heads_seeds{pref}.json", "w"), indent=2)
print(json.dumps(summ))
print("SEEDS_DONE")
