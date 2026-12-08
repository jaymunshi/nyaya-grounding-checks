"""Gated-reasoning arms on the eval4 prompts (same 150 RAGTruth test prompts, same answers for never/always).

New arms:
  fusion        thinking off, decoded token by token; at each sentence end the trained sentence head (heads_head.npz)
                reads the hidden state the model already computed. If it fires, the sentence is withdrawn, a thinking
                block naming it is inserted (<think> ... </think>, budget --think_budget), and the answer continues.
                At most --max_iv interventions per answer. Only the visible answer is scored.
  judge         Gate 1: the query head (query_gate_head.npz) reads the prompt-end state before any answer token; if it
                flags the prompt, the answer is eval4's `always` answer (thinking on), else eval4's `never` answer.
  judge_fusion  judge-flagged prompts get `always`, the rest get `fusion`.
judge and judge_fusion reuse eval4 generations (greedy, so regeneration would be identical) and charge their tokens.
Writes eval5.jsonl with all eval4 fields plus the new arms; score with eval4_score.py --arms.
"""
import argparse
import json
import re
import time

import numpy as np
import torch

from common import load_model
from eval4 import prompt_ids

END = re.compile(r"[.!?][\"')\]]?\s*$")


def head_score(head, h):
    x = (h.float().cpu().numpy() - head["mean"]) / head["scale"]
    return float(1 / (1 + np.exp(-(x @ head["coef"][0] + head["intercept"][0]))))


def fusion_answer(tok, model, head, layer, p_ids, max_new, think_budget, max_iv, thr):
    eos = {tok.eos_token_id, tok.convert_tokens_to_ids("<|im_end|>")}
    close = tok.convert_tokens_to_ids("</think>")
    ctx = list(p_ids)       # everything the model has seen (prompt, answer, inserted thinking)
    ans = []                # visible answer tokens
    sent0, mark = 0, len(ctx)   # where the current sentence starts, in ans and in ctx
    feed, cache, iv, spent, flagged, scored = ctx, None, 0, 0, [], False
    while len(ans) < max_new:
        with torch.no_grad():
            out = model(input_ids=torch.tensor([feed], device="cuda:0"), past_key_values=cache, use_cache=True,
                        output_hidden_states=True)
        cache = out.past_key_values
        # did the answer token just fed close a sentence? score its hidden state (the position the head was trained on)
        sent = tok.decode(ans[sent0:])
        if scored and END.search(sent) and len(sent.strip()) >= 15:
            if iv < max_iv and head_score(head, out.hidden_states[layer][0, -1]) >= thr:
                iv += 1
                flagged.append(sent.strip())
                ans = ans[:sent0]
                note = (f"<think>\nI was about to write: \"{sent.strip()}\" This may not be supported by the context. "
                        f"Let me check it against the context before continuing.\n")
                ctx = ctx[:mark] + tok(note, add_special_tokens=False)["input_ids"]
                gen = model.generate(input_ids=torch.tensor([ctx], device="cuda:0"), max_new_tokens=think_budget,
                                     do_sample=False, eos_token_id=[close, *eos], pad_token_id=tok.eos_token_id)
                think = gen[0, len(ctx):].tolist()
                think = think[:think.index(close)] if close in think else [t for t in think if t not in eos]
                spent += len(think)
                ctx = ctx + think + tok("\n</think>\n\n", add_special_tokens=False)["input_ids"]
                feed, cache, scored = ctx, None, False
                sent0, mark = len(ans), len(ctx)
                continue
            sent0, mark = len(ans), len(ctx)
        nxt = int(out.logits[0, -1].argmax())
        if nxt in eos:
            break
        ans.append(nxt)
        ctx.append(nxt)
        feed, scored = [nxt], True
    return tok.decode(ans, skip_special_tokens=True).strip(), len(ans) + spent, flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="/workspace/nyaya/out/eval4.jsonl")
    ap.add_argument("--out", default="/workspace/nyaya/out/eval5.jsonl")
    ap.add_argument("--head", default="/workspace/nyaya/out/heads_head.npz")
    ap.add_argument("--qhead", default="/workspace/nyaya/out/query_gate_head.npz")
    ap.add_argument("--answer_budget", type=int, default=300)
    ap.add_argument("--think_budget", type=int, default=384)
    ap.add_argument("--max_iv", type=int, default=3)
    ap.add_argument("--resume", action="store_true", help="append, skipping prompts already in --out")
    ap.add_argument("--train", default="/workspace/nyaya/out/hs_train.npz")
    ap.add_argument("--shard", default="", help="i/n: process every n-th prompt starting at i, write to --out.s<i>")
    a = ap.parse_args()

    tok, model = load_model()
    head, qhead = dict(np.load(a.head)), dict(np.load(a.qhead))
    L, QL = int(str(head["layer"]).lstrip("L")), int(str(qhead["layer"]).lstrip("L"))
    # second operating point, fixed from training data before any eval5 output existed: flag the same share of training
    # sentences as are hallucinated (11.9%). The pre-registered threshold (head["thr"], response-level, fit on other
    # models' responses) fired on 8.7% of Qwen's own eval4 answers vs HHEM's 18%; both arms are reported.
    tr = np.load(a.train)
    s_tr = 1 / (1 + np.exp(-((((tr[f"L{L}"].astype(np.float32) - head["mean"]) / head["scale"]) @ head["coef"][0])
                             + head["intercept"][0])))
    thr_prev = float(np.quantile(s_tr, 1 - tr["y"].mean()))
    print(f"thr pre-registered {float(head['thr']):.3f}, prevalence-matched {thr_prev:.3f}", flush=True)
    recs = [json.loads(l) for l in open(a.inp)]
    dest = a.out
    if a.shard:
        i, n = map(int, a.shard.split("/"))
        recs, dest = recs[i::n], f"{a.out}.s{i}"
    if a.resume:
        done = set()
        for f in {a.out, dest}:
            try:
                done |= {json.loads(l)["id"] for l in open(f)}
            except FileNotFoundError:
                pass
        recs = [r for r in recs if r["id"] not in done]
        print(f"resume: {len(done)} done, {len(recs)} to go", flush=True)
    out, t0 = open(dest, "a" if a.resume else "w"), time.time()
    for k, r in enumerate(recs):
        row = {"context": r["context"], "query": r["query"]}
        p = prompt_ids(tok, row, thinking=False)
        with torch.no_grad():
            hq = model(input_ids=torch.tensor([p], device="cuda:0"), output_hidden_states=True).hidden_states[QL][0, -1]
        r["judge_score"] = head_score(qhead, hq)
        r["judge_flag"] = r["judge_score"] >= float(qhead["thr"])
        r["fusion"], r["fusion_tokens"], r["fusion_flagged"] = fusion_answer(
            tok, model, head, L, p, a.answer_budget, a.think_budget, a.max_iv, float(head["thr"]))
        r["fusion_prev"], r["fusion_prev_tokens"], r["fusion_prev_flagged"] = fusion_answer(
            tok, model, head, L, p, a.answer_budget, a.think_budget, a.max_iv, thr_prev)
        # unbatched no-intervention baseline: identical to the fusion answer when neither fusion arm intervened
        # (verified, diag_decode.json); generated only where one did. eval4's `never` is batched with left padding,
        # which changes greedy output on this hybrid model, so fusion is compared with never_single, not never.
        if r["fusion_flagged"] or r["fusion_prev_flagged"]:
            r["never_single"], r["never_single_tokens"], _ = fusion_answer(
                tok, model, head, L, p, a.answer_budget, a.think_budget, 0, 2.0)
        else:
            r["never_single"], r["never_single_tokens"] = r["fusion"], r["fusion_tokens"]
        pick = "always" if r["judge_flag"] else "never"
        r["judge"], r["judge_tokens"] = r[pick], r[f"{pick}_tokens"]
        pick = "always" if r["judge_flag"] else "fusion"
        r["judge_fusion"], r["judge_fusion_tokens"] = r[pick], r[f"{pick}_tokens"]
        pick = "always" if r["judge_flag"] else "fusion_prev"
        r["judge_fusion_prev"], r["judge_fusion_prev_tokens"] = r[pick], r[f"{pick}_tokens"]
        out.write(json.dumps(r) + "\n")
        out.flush()
        if k % 10 == 0:
            print(f"{k + 1}/{len(recs)} iv={len(r['fusion_flagged'])}/{len(r['fusion_prev_flagged'])} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("EVAL5_GEN_DONE", a.out)


if __name__ == "__main__":
    main()
