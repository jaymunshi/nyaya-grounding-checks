"""Audit 2026-11-22: temporal D (blocked = wrong) vs C, and the pre-registered primary 'gap 27B - 0.8B per arm'.
Cluster bootstrap over the 40 cases, 2,000 resamples, seed 7."""
import json, numpy as np
D = "results/temporal/qwen/"
M = {"0.8B": "Qwen3.5-0.8B", "2B": "Qwen3.5-2B", "4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "qwen38-27b"}
def per(m, arm):
    rs = [json.loads(l) for l in open(f"{D}gen_{m}.jsonl", encoding="utf-8")]
    return np.array([np.mean([r["verdict_ok"] and not (arm == "D_enforce" and r["blocked"]) for r in rs
                              if r["arm"] == arm and r["id"] == i]) for i in range(40)])
def ci(x, rng):
    bs = [x[rng.integers(0, 40, 40)].mean() for _ in range(2000)]
    return f"{100*x.mean():+.1f} [{100*np.percentile(bs,2.5):+.1f}, {100*np.percentile(bs,97.5):+.1f}]"
rng = np.random.default_rng(7)
for s, m in M.items():
    print("D-C", s, ci(per(m, "D_enforce") - per(m, "C_tagged"), rng))
for arm in ("A_nodate", "B_text", "C_tagged", "D_enforce"):
    print("gap 27B-0.8B", arm, ci(per(M["27B"], arm) - per(M["0.8B"], arm), rng))
