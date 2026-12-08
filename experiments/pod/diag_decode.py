"""Diagnostic: why do fusion answers without any intervention differ from eval4's `never` answers?
For 6 prompts where they differ, compare (a) model.generate on the single prompt (no padding), (b) the fusion decode
loop with interventions disabled, (c) eval4's batched `never` answer (left-padded batch of 8), (d) eval5's fusion answer.
If (a) == (b) the loop is correct and the batched baseline is the odd one out; if (a) != (b) the loop is wrong."""
import json

import numpy as np
import torch

from common import load_model
from eval4 import generate, prompt_ids
from eval5 import fusion_answer

recs = [json.loads(l) for l in open("/workspace/nyaya/out/eval5.jsonl")]
diff = [r for r in recs if not r["fusion_flagged"] and r["fusion"].strip() != r["never"].strip()][:6]
tok, model = load_model()
head = dict(np.load("/workspace/nyaya/out/heads_head.npz"))
L = int(str(head["layer"]).lstrip("L"))
out = []
for r in diff:
    p = prompt_ids(tok, {"context": r["context"], "query": r["query"]}, thinking=False)
    single, _ = generate(tok, model, [p], 300)
    loop, _, _ = fusion_answer(tok, model, head, L, p, 300, 384, 0, 2.0)   # max_iv=0: never intervenes
    res = {"id": r["id"], "task": r["task"], "single_eq_loop": single[0].strip() == loop.strip(),
           "single_eq_never_batched": single[0].strip() == r["never"].strip(),
           "loop_eq_fusion_eval5": loop.strip() == r["fusion"].strip(),
           "len_single_loop_never": [len(single[0]), len(loop), len(r["never"])]}
    out.append(res)
    print(json.dumps(res), flush=True)
json.dump(out, open("/workspace/nyaya/out/diag_decode.json", "w"), indent=1)
print("DIAG_DONE")
