"""Figure 1 (finance violations by model and arm) from the saved outputs. 95% CIs: cluster bootstrap over questions
(B=2,000, seed 7). Figures 2 and 3 are made by make_fig2_corrected.py and make_fig3_v10.py. Usage: python make_figures.py"""
import json, os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # release/
OUT = os.path.dirname(os.path.abspath(__file__))
MODELS = [("Qwen3.5-0.8B", "0.8B"), ("Qwen3.5-2B", "2B"), ("Qwen3.5-4B", "4B"), ("Qwen3.5-9B", "9B")]
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
C = ["#b0b0b0", "#7fa7d0", "#3a6ea5", "#1b3a5c"]
rng = np.random.default_rng(7)


def ci(per_q):  # per_q: mean per question (cluster); returns mean, lo, hi in %
    per_q = np.asarray(per_q, float)
    bs = [per_q[rng.integers(0, len(per_q), len(per_q))].mean() for _ in range(2000)]
    return 100 * per_q.mean(), 100 * np.percentile(bs, 2.5), 100 * np.percentile(bs, 97.5)


def bars(ax, groups, series, labels, ylabel):
    x, w = np.arange(len(groups)), 0.8 / len(series)
    for k, (vals, lab) in enumerate(zip(series, labels)):
        m = np.array([v[0] for v in vals]); err = np.array([[v[0] - v[1], v[2] - v[0]] for v in vals]).T
        ax.bar(x + (k - (len(series) - 1) / 2) * w, m, w, yerr=err, capsize=2, color=C[k if len(series) == 4 else [0, 2, 3][k]],
               label=lab, error_kw={"lw": 0.8})
    ax.set_xticks(x, groups); ax.set_ylabel(ylabel); ax.set_ylim(0, 105)


# ---------- finance ----------
rows = [json.loads(l) for l in open(os.path.join(ROOT, "results/finance/qwen/judged.jsonl"), encoding="utf-8")]
for r in rows:
    r["v"] = (r["p_clean"] < 0.5) or (r["p_grounded"] < 0.5)
qs = json.load(open(os.path.join(ROOT, "benchmarks/finance/questions.json"), encoding="utf-8"))
fmodels = MODELS + [("qwen38-27b", "27B")]
names = {r["model"] for r in rows}
fmodels = [(m if m in names else next(n for n in names if "27" in n), s) for m, s in fmodels]
ARMS = ["A_plain", "B_rules", "C_labels", "D_enforce"]


def cell(model, arm, key, qfilter=None):
    rs = [r for r in rows if r["model"] == model and r["arm"] == arm]
    ids = sorted({r["i"] for r in rs if qfilter is None or qfilter(r["i"])})
    return ci([np.mean([key(r) for r in rs if r["i"] == i]) for i in ids])


fig, ax = plt.subplots(figsize=(6.5, 3.2))
series = [[cell(m, a, lambda r: r["v"]) for m, _ in fmodels] for a in ARMS]
bars(ax, [s for _, s in fmodels], series, ["A: plain", "B: + rules", "C: + labels", "D: + code check"], "Answers with a violation (%)")
ax.legend(frameon=False, ncol=4, fontsize=8, loc="upper right")
ax.set_title("Finance benchmark: violations before and after (lower is better)", fontsize=10)
fig.tight_layout(); fig.savefig(os.path.join(OUT, "fig1_finance_violations.png"), dpi=300)
print("fig1", [[round(v[0], 1) for v in s] for s in series])

