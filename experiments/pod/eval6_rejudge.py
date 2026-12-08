"""POST-HOC re-judging of eval6 (decided after seeing the pre-registered result, and labelled so in the paper).
The pre-registered judge (rule prompt vs the original record) requires every number to appear verbatim in the record,
so it counts correct code-computed values (mean review stars, review count, normalised hours) in the typed-facts arms
as hallucinations: 67 of the 70 answers flagged only in nyaya_rules contain such values. Two alternative references,
applied identically to all four arms:
  A  rule prompt vs the typed-fact list (every record fact plus the code-computed values; same for all arms)
  B  generic prompt ("Is the text supported by the source?") vs the original record
"""
import json

import numpy as np

import nyaya_prompt as npm
from common import load_model
from verify600 import GENERIC_PROMPT, TEXT_PROMPT

ARMS = ("raw", "raw_rules", "nyaya", "nyaya_rules")
P = "/workspace/nyaya/out/eval6.jsonl"


def boot(a, b, n=2000):
    rng = np.random.default_rng(7)
    d = [a[s].mean() - b[s].mean() for s in (rng.choice(len(a), len(a)) for _ in range(n))]
    return [round(100 * (a.mean() - b.mean()), 2), round(100 * float(np.percentile(d, 2.5)), 2),
            round(100 * float(np.percentile(d, 97.5)), 2)]


recs = [json.loads(l) for l in open(P)]
tok, model = load_model()
j = object.__new__(npm.Judge)
j.tok, j.model = tok, model
j.cont = {k: tok.encode(v, add_special_tokens=False) for k, v in npm.LABELS.items()}
for c in recs:
    for arm in ARMS:
        npm.PROMPT = TEXT_PROMPT
        c[f"{arm}_pA"] = j.score(c["nyaya_context"][:8000], c[arm])
        npm.PROMPT = GENERIC_PROMPT
        c[f"{arm}_pB"] = j.score(c["context"][:6000], c[arm])
res = {"n": len(recs), "note": "post-hoc", "A_rule_vs_typed_facts": {}, "B_generic_vs_record": {}}
for key, tag in (("A_rule_vs_typed_facts", "pA"), ("B_generic_vs_record", "pB")):
    H = {arm: np.array([c[f"{arm}_{tag}"] < 0.5 for c in recs]) for arm in ARMS}
    res[key] = {arm: round(100 * H[arm].mean(), 2) for arm in ARMS}
    res[key]["nyaya_rules_vs_raw_rules"] = boot(H["nyaya_rules"], H["raw_rules"])
    res[key]["nyaya_vs_raw"] = boot(H["nyaya"], H["raw"])
json.dump(res, open("/workspace/nyaya/out/eval6_rejudge.json", "w"), indent=2)
with open("/workspace/nyaya/out/eval6_rejudged.jsonl", "w") as f:
    for c in recs:
        f.write(json.dumps(c) + "\n")
print(json.dumps(res, indent=2))
print("REJUDGE_DONE")
