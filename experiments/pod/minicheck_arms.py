"""Third judge for the gated-reasoning arms: Bespoke-MiniCheck-7B (different model family from the Qwen generator,
AUROC 0.891 on the 600 rows, 0.816 on Data2txt). Same protocol as minicheck_ragtruth.py: sentence-level support,
response = minimum; hallucinated if 1 - min support > 0.5. Paired bootstrap vs `never` (batched) and fusion vs
never_single. Runs in venv-mc."""
import json
import re

import numpy as np
from minicheck.minicheck import MiniCheck

ARMS = ["never", "always", "selftag", "heads", "judge", "fusion", "judge_fusion", "fusion_prev", "judge_fusion_prev",
        "never_single"]


def sents(text):
    out = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) > 15]
    return out or [text or "."]


def boot(a, b, n=2000):
    rng = np.random.default_rng(7)
    d = [a[s].mean() - b[s].mean() for s in (rng.choice(len(a), len(a)) for _ in range(n))]
    return [round(100 * (a.mean() - b.mean()), 2), round(100 * float(np.percentile(d, 2.5)), 2),
            round(100 * float(np.percentile(d, 97.5)), 2)]


def main():
    recs = [json.loads(l) for l in open("/workspace/nyaya/out/eval5.jsonl")]
    uniq, docs, claims, owner = {}, [], [], []
    for r in recs:
        for arm in ARMS:
            key = (r["id"], r[arm])
            if key in uniq:
                continue
            uniq[key] = len(uniq)
            for s in sents(r[arm]):
                docs.append(r["context"]); claims.append(s); owner.append(uniq[key])
    print(f"{len(uniq)} unique answers, {len(claims)} sentences", flush=True)
    scorer = MiniCheck(model_name="Bespoke-MiniCheck-7B", enable_prefix_caching=True, cache_dir="/workspace/nyaya/models/minicheck")
    _, prob, _, _ = scorer.score(docs=docs, claims=claims)
    support = np.ones(len(uniq))
    for o, p in zip(owner, prob):
        support[o] = min(support[o], p)
    H = {arm: np.array([1 - support[uniq[(r["id"], r[arm])]] > 0.5 for r in recs]) for arm in ARMS}
    task = np.array([r["task"] for r in recs])
    res = {"n": len(recs), "arms": {}}
    for arm in ARMS:
        res["arms"][arm] = {"minicheck_rate": round(100 * H[arm].mean(), 2), "delta_vs_never": boot(H[arm], H["never"]),
                            "per_task": {t: round(100 * H[arm][task == t].mean(), 2) for t in sorted(set(task))},
                            "mean_tokens": round(float(np.mean([r[f"{arm}_tokens"] for r in recs])), 1)}
    res["fusion_vs_never_single"] = boot(H["fusion"], H["never_single"])
    res["fusion_prev_vs_never_single"] = boot(H["fusion_prev"], H["never_single"])
    res["judge_vs_always"] = boot(H["judge"], H["always"])
    json.dump(res, open("/workspace/nyaya/out/minicheck_arms.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    print("MC_ARMS_DONE")


if __name__ == "__main__":   # vLLM starts its engine with spawn
    main()
