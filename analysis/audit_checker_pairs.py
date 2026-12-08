"""Audit 2026-11-22: paired bootstrap AUROC differences on the 600 RAGTruth rows (1,000 resamples, seed 7)."""
import json, numpy as np
def load(f): return {r["id"]: r for r in json.load(open(f))}
K, R, G = load("results/ragtruth/kev600.json"), load("results/ragtruth/verify600.json"), load("results/ragtruth/verify600_generic.json")
ids = sorted(set(K) & set(R) & set(G)); print("rows", len(ids))
y = np.array([K[i]["y"] for i in ids], bool); task = np.array([K[i]["task"] for i in ids])
s = {n: np.array([d[i]["p_halluc"] for i in ids]) for n, d in (("kev", K), ("rule", R), ("generic", G))}
def auc(yy, pp):
    o = np.argsort(pp); r = np.empty(len(pp)); r[o] = np.arange(1, len(pp) + 1)
    _, inv, cnt = np.unique(pp, return_inverse=True, return_counts=True)  # average ties
    sums = np.bincount(inv, r); r = (sums / cnt)[inv]
    n1 = yy.sum(); n0 = len(yy) - n1
    return (r[yy].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)
def pair(a, b, mask=None):
    m = np.ones(len(y), bool) if mask is None else mask
    yy, pa, pb = y[m], s[a][m], s[b][m]; rng = np.random.default_rng(7); d = []
    for _ in range(1000):
        k = rng.integers(0, len(yy), len(yy))
        if yy[k].all() or not yy[k].any(): continue
        d.append(auc(yy[k], pa[k]) - auc(yy[k], pb[k]))
    return round(auc(yy, pa) - auc(yy, pb), 3), round(float(np.percentile(d, 2.5)), 3), round(float(np.percentile(d, 97.5)), 3)
for n in s: print(n, round(auc(y, s[n]), 3))
print("kev-rule", pair("kev", "rule")); print("kev-generic", pair("kev", "generic"))
print("rule-generic", pair("rule", "generic"))
for t in ("Data2txt", "QA", "Summary"): print("rule-generic", t, pair("rule", "generic", task == t))
