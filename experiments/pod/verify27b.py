"""Prompted verification with Qwen3.8-27B: the stronger baseline a reviewer asked for.

Same prompt, same 150 RAGTruth Data2txt rows (the first 150 in split order) and same label-continuation scoring as
the 2026-09 Qwen3-1.7B run (nyaya_prompt.py); only the model changes (4-bit NF4 via common.load_model).
Reports AUROC (threshold-free) and balanced accuracy at fixed thresholds, row and sentence level.
"""
import json
import re

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

import nyaya_prompt as npm
from common import load_model


class Judge27(npm.Judge):
    def __init__(self):  # noqa: D107  reuse score(); swap the loader
        self.tok, self.model = load_model()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in npm.LABELS.items()}


def main():
    ds = [r for r in load_dataset("wandb/RAGTruth-processed")["test"] if r["task_type"] == "Data2txt"][:150]
    j = Judge27()
    out = {}
    for level in ("row", "sentence"):
        rows = []
        for r in ds:
            rec = r["context"][:6000]
            if level == "row":
                g = j.score(rec, r["output"])
            else:
                sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["output"]) if len(s.strip()) > 15][:8]
                g = min(j.score(rec, s) for s in (sents or [r["output"]]))
            rows.append({"id": r["id"], "y": bool(json.loads(r["hallucination_labels"])), "grounded": g})
        y = np.array([r["y"] for r in rows]); s = 1 - np.array([r["grounded"] for r in rows])
        out[level] = {"auroc": round(float(roc_auc_score(y, s)), 3),
                      "bacc": {str(t): round(npm.bacc([(r["y"], r["grounded"] < t) for r in rows]) * 100, 2)
                               for t in (0.1, 0.3, 0.5, 0.7, 0.9)},
                      "score_spread": [round(float(np.quantile(1 - s, q)), 3) for q in (0, .25, .5, .75, 1)]}
        json.dump(rows, open(f"/workspace/nyaya/out/verify27b_{level}.json", "w"))
        print(level, json.dumps(out[level]), flush=True)
    out["ref_qwen3_1.7b"] = {"row_bacc": 50.00, "sentence_bacc_best": 53.01}
    json.dump(out, open("/workspace/nyaya/out/verify27b.json", "w"), indent=2)
    print("VERIFY27B_DONE")


if __name__ == "__main__":
    main()
