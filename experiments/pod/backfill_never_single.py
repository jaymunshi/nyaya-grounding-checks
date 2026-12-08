"""Add never_single to the first 150 eval5 records (written before the field existed): unbatched, no intervention."""
import json

import numpy as np

from common import load_model
from eval4 import prompt_ids
from eval5 import fusion_answer

P = "/workspace/nyaya/out/eval5.jsonl"
recs = [json.loads(l) for l in open(P)]
tok, model = load_model()
head = dict(np.load("/workspace/nyaya/out/heads_head.npz"))
L = int(str(head["layer"]).lstrip("L"))
n = 0
for r in recs:
    if "never_single" in r:
        continue
    if r["fusion_flagged"] or r["fusion_prev_flagged"]:
        p = prompt_ids(tok, {"context": r["context"], "query": r["query"]}, thinking=False)
        r["never_single"], r["never_single_tokens"], _ = fusion_answer(tok, model, head, L, p, 300, 384, 0, 2.0)
        n += 1
    else:
        r["never_single"], r["never_single_tokens"] = r["fusion"], r["fusion_tokens"]
open(P, "w").write("".join(json.dumps(r) + "\n" for r in recs))
print(f"backfilled {n} generations, {len(recs)} records")
print("BACKFILL_DONE")
