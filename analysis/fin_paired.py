"""fin70v2 paired arm differences, cluster bootstrap over the 70 questions (B=2000, seed 7), any violation =
27B judge policy OR grounding (p < 0.5), as in the paper's Table 10."""
import json, sys
import numpy as np
recs = [json.loads(l) for l in open(sys.argv[1], encoding="utf-8")]
for r in recs:
    r["v"] = (r["p_clean"] < 0.5) or (r["p_grounded"] < 0.5)
rng = np.random.default_rng(7)
for m in sorted({r["model"] for r in recs}):
    per = {}
    for arm in ("A_plain", "B_rules", "C_labels", "D_enforce"):
        d = {}
        for r in recs:
            if r["model"] == m and r["arm"] == arm:
                d.setdefault(r["i"], []).append(r["v"])
        per[arm] = np.array([np.mean(d[i]) for i in sorted(d)])
    out = []
    for a, b in (("D_enforce", "C_labels"), ("C_labels", "B_rules"), ("D_enforce", "B_rules")):
        x = per[a] - per[b]
        bs = [x[rng.choice(len(x), len(x))].mean() for _ in range(2000)]
        out.append(f"{a[0]}-{b[0]} {100*x.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]")
    print(f"{m:40s}", " | ".join(out))
