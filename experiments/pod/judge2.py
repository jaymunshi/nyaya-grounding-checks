"""Second judge for the gated-reasoning arms, and Gate 1 checked against Qwen's own failures.

Judge 2 = the prompted Qwen3.8-27B checker (label-continuation log-probabilities, verify600 prompts) on every arm's final
answer; hallucinated if p(grounded) < 0.5. HHEM (judge 1) is recomputed here so both judges score identical answers.
Reports per-arm rate under each judge, paired bootstrap delta vs `never`, judge agreement, and the AUROC of the Gate 1
query score against whether Qwen's own `never` answer was judged hallucinated (by each judge).
Note: judge 2 is the same base model as the generator, so it is not independent of it; HHEM is. Both are reported.
"""
import argparse
import json

import numpy as np
from sklearn.metrics import roc_auc_score

import nyaya_prompt as npm
from hhem_patch import load_hhem
from verify27b import Judge27
from verify600 import RECORD_PROMPT, TEXT_PROMPT

ARMS = ["never", "always", "selftag", "heads", "judge", "fusion", "judge_fusion", "fusion_prev",
        "judge_fusion_prev", "never_single"]


def boot_delta(a, b, n=1000, seed=7):
    rng = np.random.default_rng(seed)
    idx = np.arange(len(a))
    d = [a[s].mean() - b[s].mean() for s in (rng.choice(idx, len(idx)) for _ in range(n))]
    return [round(100 * (a.mean() - b.mean()), 2), round(100 * float(np.percentile(d, 2.5)), 2),
            round(100 * float(np.percentile(d, 97.5)), 2)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/workspace/nyaya/out/eval5.jsonl")
    ap.add_argument("--out", default="/workspace/nyaya/out/judge2.json")
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.inp)]
    arms = [x for x in ARMS if x in recs[0]]

    hhem = load_hhem().to("cuda:0")
    h = {}
    for arm in arms:
        s = []
        for i in range(0, len(recs), 16):
            s += [float(x) for x in hhem.predict([(r["context"], r[arm]) for r in recs[i:i + 16]])]
        h[arm] = np.array(s) < 0.5
    del hhem

    j = Judge27()
    q = {arm: [] for arm in arms}
    cache = {}
    for k, r in enumerate(recs):
        npm.PROMPT = RECORD_PROMPT if r["task"] == "Data2txt" else TEXT_PROMPT
        for arm in arms:
            key = (r["id"], r[arm])
            if key not in cache:  # judge/judge_fusion reuse other arms' answers
                cache[key] = j.score(r["context"][:6000], r[arm])
            q[arm].append(cache[key] < 0.5)
        if k % 25 == 0:
            print(k, len(recs), flush=True)
    q = {arm: np.array(v) for arm, v in q.items()}

    res = {"n": len(recs), "arms": {}}
    for arm in arms:
        res["arms"][arm] = {
            "hhem_rate": round(100 * h[arm].mean(), 2), "hhem_delta_vs_never": boot_delta(h[arm], h["never"]),
            "judge2_rate": round(100 * q[arm].mean(), 2), "judge2_delta_vs_never": boot_delta(q[arm], q["never"]),
            "agreement": round(100 * float((h[arm] == q[arm]).mean()), 1),
            "mean_tokens": round(float(np.mean([r[f"{arm}_tokens"] for r in recs])), 1)}
    if "judge_score" in recs[0]:
        s = np.array([r["judge_score"] for r in recs])
        res["gate1_vs_qwen_own"] = {
            "auroc_vs_hhem_never": round(float(roc_auc_score(h["never"], s)), 3) if len(set(h["never"])) == 2 else None,
            "auroc_vs_judge2_never": round(float(roc_auc_score(q["never"], s)), 3) if len(set(q["never"])) == 2 else None,
            "flag_rate": round(100 * float(np.mean([r["judge_flag"] for r in recs])), 1)}
    json.dump(res, open(a.out, "w"), indent=2)
    print(json.dumps(res, indent=2))
    print("JUDGE2_DONE")


if __name__ == "__main__":
    main()
