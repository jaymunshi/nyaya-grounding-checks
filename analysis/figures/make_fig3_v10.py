"""Figure 3 for v10: temporal verdict accuracy, arm D scored as pre-registered (blocked after two retries = wrong).
Cluster bootstrap over the 40 cases (2,000 resamples, seed 7), as v14/make_figures.py. Styled like the template figure.
Usage: python make_fig3_v10.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # release/
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig3_temporal_v12.png")  # v12: title names the condition
TF = {"0.8B": "Qwen3.5-0.8B", "2B": "Qwen3.5-2B", "4B": "Qwen3.5-4B", "9B": "Qwen3.5-9B", "27B": "qwen38-27b"}
ARMS = [("A_nodate", "No Date"), ("B_text", "Date in Text"), ("C_tagged", "Date-tagged Facts"),
        ("D_enforce", "Tagged + Code Check\n(blocked = wrong)")]
COLORS = ["#b0b0b0", "#7fa7d0", "#3a6ea5", "#1b3a5c"]
rng = np.random.default_rng(7)


def ci(per_q):
    per_q = np.asarray(per_q, float)
    bs = [per_q[rng.integers(0, len(per_q), len(per_q))].mean() for _ in range(2000)]
    return 100 * per_q.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


series = [[] for _ in ARMS]
for m in TF.values():
    rs = [json.loads(l) for l in open(os.path.join(ROOT, f"results/temporal/qwen/gen_{m}.jsonl"), encoding="utf-8")]
    for k, (a, _) in enumerate(ARMS):
        ra = [r for r in rs if r["arm"] == a]
        ok = lambda r: r["verdict_ok"] and not r.get("blocked", False)
        series[k].append(ci([np.mean([ok(r) for r in ra if r["id"] == i]) for i in range(40)]))

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.8, 4.4))
x, w = np.arange(len(TF)), 0.2
for k, ((_, lab), vals) in enumerate(zip(ARMS, series)):
    m = np.array([v[0] for v in vals]); err = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T
    ax.bar(x + (k - 1.5) * w, m, w, yerr=err, capsize=2.5, color=COLORS[k], label=lab, error_kw={"lw": 1.0})
ax.set_xticks(x, list(TF), fontsize=17)
ax.tick_params(axis="y", labelsize=15)
ax.set_ylim(0, 105); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Correct Verdicts (%)", fontsize=17)
ax.set_title("Date-dependent Questions: Correct Verdicts\nby Date Condition (higher is better)", fontsize=17)
ax.legend(frameon=False, ncol=2, fontsize=13, loc="upper center", bbox_to_anchor=(0.5, -0.11), handlelength=2.2)
fig.tight_layout(); fig.savefig(OUT, dpi=300)
print("wrote", OUT)
print([[round(v[0], 1) for v in s] for s in series])
