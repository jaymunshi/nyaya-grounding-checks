"""Prompted Qwen3.8-27B checker on the head's 600 test responses (all tasks), same scoring as nyaya_prompt.py
(label-continuation log-probabilities). Data2txt keeps the 2026-09 record prompt; QA/Summary use the same rules with
'source text' in place of 'data record'. Response-level AUROC, compared with the head and HHEM on identical rows."""
import json
import os

import numpy as np
from datasets import load_dataset
from sklearn.metrics import roc_auc_score

import nyaya_prompt as npm
from verify27b import Judge27

RECORD_PROMPT = npm.PROMPT
GENERIC = os.environ.get("VERIFY_PROMPT") == "generic"  # control: same scoring, no grounding rules
GENERIC_PROMPT = """Is the text supported by the source?

SOURCE:
{record}

TEXT: {text}

Verdict (one word, SUPPORTED or CONTRADICTED):"""
SUFFIX = "_generic" if GENERIC else ""
TEXT_PROMPT = npm.PROMPT.replace("against a data record", "against a source text").replace(
    "appear in the record", "appear in the source").replace("absent from the record", "absent from the source").replace(
    "any field of the record", "anything in the source").replace("RECORD:", "SOURCE:")


def main():
    te = np.load("/workspace/nyaya/out/hs_test.npz")
    ids = sorted(set(str(r) for r in te["rid"]))
    ds = {str(r["id"]): r for r in load_dataset("wandb/RAGTruth-processed")["test"] if str(r["id"]) in ids}
    j = Judge27()
    out = []
    for k, i in enumerate(ids):
        r = ds[i]
        npm.PROMPT = GENERIC_PROMPT if GENERIC else (RECORD_PROMPT if r["task_type"] == "Data2txt" else TEXT_PROMPT)
        g = j.score(r["context"][:6000], r["output"])
        out.append({"id": i, "task": r["task_type"], "y": bool(json.loads(r["hallucination_labels"])), "p_halluc": 1 - g})
        if k % 100 == 0:
            print(k, flush=True)
    json.dump(out, open(f"/workspace/nyaya/out/verify600{SUFFIX}.json", "w"))
    y = np.array([o["y"] for o in out]); p = np.array([o["p_halluc"] for o in out]); t = np.array([o["task"] for o in out])
    res = {"ALL": round(roc_auc_score(y, p), 3)}
    for task in sorted(set(t)):
        res[task] = round(roc_auc_score(y[t == task], p[t == task]), 3)
    print(json.dumps({f"prompted27b{SUFFIX}_auroc": res}), flush=True)
    json.dump(res, open(f"/workspace/nyaya/out/verify600{SUFFIX}_summary.json", "w"))
    print("VERIFY600_DONE")


if __name__ == "__main__":
    main()
