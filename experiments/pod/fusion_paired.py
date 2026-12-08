"""Fusion vs its matched baseline (never_single: same unbatched decoding, no intervention), HHEM judge, paired over the
450 prompts; differences can only arise on prompts where fusion intervened."""
import json

import numpy as np

from hhem_patch import load_hhem

recs = [json.loads(l) for l in open("/workspace/nyaya/out/eval5.jsonl")]
hh = load_hhem().to("cuda:0")
S = {}
for arm in ("never_single", "fusion", "fusion_prev"):
    s = []
    for i in range(0, len(recs), 16):
        s += [float(x) for x in hh.predict([(r["context"], r[arm]) for r in recs[i:i + 16]])]
    S[arm] = np.array(s) < 0.5
rng = np.random.default_rng(7)
res = {"n": len(recs)}
for arm, flag in (("fusion", "fusion_flagged"), ("fusion_prev", "fusion_prev_flagged")):
    m = np.array([bool(r[flag]) for r in recs])
    d = S[arm].astype(int) - S["never_single"].astype(int)
    boots = [d[rng.choice(len(d), len(d))].mean() for _ in range(2000)]
    res[arm] = {"intervened_prompts": int(m.sum()),
                "rate": round(100 * S[arm].mean(), 2), "never_single_rate": round(100 * S["never_single"].mean(), 2),
                "delta": [round(100 * d.mean(), 2), round(100 * float(np.percentile(boots, 2.5)), 2),
                          round(100 * float(np.percentile(boots, 97.5)), 2)],
                "on_intervened": {"fixed": int(((d == -1) & m).sum()), "broken": int(((d == 1) & m).sum()),
                                  "unchanged": int(((d == 0) & m).sum())},
                "extra_tokens_mean": round(float(np.mean([r[f"{arm}_tokens"] - r["never_single_tokens"] for r in recs])), 1)}
json.dump(res, open("/workspace/nyaya/out/fusion_paired.json", "w"), indent=2)
print(json.dumps(res, indent=2))
