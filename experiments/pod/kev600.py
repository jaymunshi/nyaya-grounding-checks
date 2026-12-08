"""Kev-27B (open Jev-style decision model, full fine-tune of Qwen3.8-27B) as a checker on the head's 600 test responses.

One noul question per response, Kev's own encoding (kev.model.encode, options ["no", "yes"] as in kev.api.to_record)
and its pointer head with the checkpoint's fitted temperature. The backbone is loaded in NF4 (Kev serves bf16 on 80 GB;
our A40 has 46 GB), so scores may differ slightly from Kev's bf16 numbers; disclosed in the paper.
Source truncated to 6000 characters, as in verify600.py. Response-level AUROC on identical rows.
"""
import json
import sys

import numpy as np
import torch
from datasets import load_dataset
from huggingface_hub import snapshot_download
from sklearn.metrics import roc_auc_score
from transformers import AutoModel, AutoTokenizer, BitsAndBytesConfig

sys.path.insert(0, "/workspace/nyaya/kev")
from kev.model import PointerHead, encode  # noqa: E402

REV = "28be62e9"  # Kev 1.0 table: v2 full weights
INSTR = ("Is every statement in the response supported by the source? Answer no if any statement is contradicted by "
         "the source or is absent from it.")


def main():
    d = snapshot_download("jaredpalmer/kev-27b", revision=REV, cache_dir="/workspace/hf")
    tok = AutoTokenizer.from_pretrained(d)
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    lm = AutoModel.from_pretrained(d, quantization_config=bnb, dtype=torch.bfloat16, device_map="cuda:0").eval()
    meta = torch.load(f"{d}/head.pt", map_location="cpu")
    head = PointerHead(lm.config.hidden_size, dp=meta.get("head_dim") or 256)
    head.load_state_dict(meta["head"])
    head = head.to("cuda:0").float().eval()
    T = float(meta.get("temperature") or 1.0)
    print(f"kev-27b loaded, vram {torch.cuda.memory_allocated() / 1e9:.1f} GB, temperature {T}", flush=True)

    te = np.load("/workspace/nyaya/out/hs_test.npz")
    ids = sorted(set(str(r) for r in te["rid"]))
    ds = {str(r["id"]): r for r in load_dataset("wandb/RAGTruth-processed")["test"] if str(r["id"]) in ids}
    out = []
    for k, i in enumerate(ids):
        r = ds[i]
        rec = {"state": f"Source:\n{r['context'][:6000]}\n\nResponse:\n{r['output']}",
               "questions": [{"instr": INSTR, "options": ["no", "yes"], "label": 0}]}
        enc = encode(tok, rec, max_state=16384, max_branch=16384 + 1024)
        # one question: Kev's row form (state then its branch, positions continuing) is the plain causal sequence
        with torch.no_grad():
            h = lm(input_ids=torch.tensor([enc["ids"]], device="cuda:0")).last_hidden_state[0].float()
            z = head(h[enc["decide_idx"][0]], h[torch.tensor(enc["opt_idx"][0], device="cuda:0")]) / T
            p = torch.softmax(z, -1).cpu().numpy()
        out.append({"id": i, "task": r["task_type"], "y": bool(json.loads(r["hallucination_labels"])),
                    "p_halluc": float(p[0])})
        if k % 100 == 0:
            print(k, flush=True)
    json.dump(out, open("/workspace/nyaya/out/kev600.json", "w"))
    y = np.array([o["y"] for o in out]); p = np.array([o["p_halluc"] for o in out]); t = np.array([o["task"] for o in out])
    res = {"ALL": round(roc_auc_score(y, p), 3)}
    for task in sorted(set(t)):
        res[task] = round(roc_auc_score(y[t == task], p[t == task]), 3)
    print(json.dumps({"kev27b_auroc": res}), flush=True)
    json.dump(res, open("/workspace/nyaya/out/kev600_summary.json", "w"))
    print("KEV600_DONE")


if __name__ == "__main__":
    main()
