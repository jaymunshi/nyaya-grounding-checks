"""Figure 2: unanswerable questions declined, Qwen models, arms A, B and D. The values are the rubric labels
(labels/unanswerable_labeled.json, labelled by an AI model under labels/RUBRIC_unanswerable.md; rebuilt by
analysis/tally.py), copied here as constants. Usage: python make_fig2_corrected.py"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fig2_finance_declined_corrected.png")
SIZES = ["0.8B", "2B", "4B", "9B", "27B"]
DECL = {"A: Plain": [33.3, 66.7, 85.2, 88.9, 81.5],          # rubric labels (the phrase match first reported 22.2/40.7/66.7/59.3/51.9)
        "B: +Rules": [59.3, 100, 100, 100, 100],
        "D: +Code Check": [77.8, 100, 100, 100, 100]}  # 4B: rubric labels (v7); the phrase match missed "does not state" (was 96.3)
COLORS = ["#b0b0b0", "#3a6ea5", "#1b3a5c"]

plt.rcParams.update({"font.family": ["Segoe UI", "DejaVu Sans"], "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(7.4, 3.85))
x, w = np.arange(len(SIZES)), 0.27
for k, (lab, v) in enumerate(DECL.items()):
    b = ax.bar(x + (k - 1) * w, v, w, color=COLORS[k], label=lab)
    ax.bar_label(b, fmt="%.0f", fontsize=8, padding=1)
ax.set_xticks(x, SIZES, fontsize=15)
ax.tick_params(axis="y", labelsize=13)
ax.set_ylim(0, 112); ax.set_yticks(range(0, 101, 20))
ax.set_ylabel("Unanswerable Questions\nDeclined (%)", fontsize=13)
ax.set_title("When the Data is Missing: How Often\nModels Decline (higher is better)", fontsize=15)
ax.legend(frameon=False, ncol=3, fontsize=13, loc="upper center", bbox_to_anchor=(0.5, -0.13), handlelength=2.2)
fig.tight_layout(); fig.savefig(OUT, dpi=300)
print("wrote", OUT)
