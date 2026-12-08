"""Four-arm evaluation of uncertainty-gated reasoning on Qwen3.8-27B (runs only if the head gate passed).

Prompts: RAGTruth test items (context + query), stratified by task. Qwen writes its own answers.
Arms (they differ only in WHEN extra reasoning is spent; Nyāya record checks are applied to every arm's final answer
in eval4_score.py):
  never    answer with thinking off
  always   answer with thinking on (budget --think_budget tokens)
  selftag  thinking off; the prompt asks the model to append [UNSURE] if any claim is not directly in the context;
           if it does, regenerate with thinking on
  heads    thinking off; teacher-force the answer, score every sentence with the trained head; if any sentence
           scores above the head's train threshold, regenerate with thinking on and the flagged sentences named
Scoring (HHEM judge, Nyāya checks, token cost, blind hand-label sample) is in eval4_score.py.
"""
import argparse
import json
import random
import re
import time

import numpy as np
import torch

from common import SYSTEM, load_model, ragtruth, sentence_spans

UNSURE = "[UNSURE]"
SELFTAG_NOTE = (f"\n\nAfter your answer, if any statement in it is not directly stated in the context, "
                f"write {UNSURE} on its own line.")


def prompt_ids(tok, row, thinking, extra=""):
    user = (f"Context:\n{row['context']}\n\n{row['query']}" if row["query"] else f"Context:\n{row['context']}") + extra
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    return tok(text, add_special_tokens=False)["input_ids"]


def generate(tok, model, batch_ids, max_new):
    """Left-padded batched greedy generation. Returns (texts, generated token counts)."""
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    L = max(len(x) for x in batch_ids)
    ids = torch.tensor([[pad] * (L - len(x)) + x for x in batch_ids], device="cuda:0")
    att = (ids != pad).long()
    for r, x in enumerate(batch_ids):  # a real token equal to pad inside the prompt must stay attended
        att[r, L - len(x):] = 1
    with torch.no_grad():
        out = model.generate(input_ids=ids, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                             pad_token_id=pad)
    gen = out[:, L:]
    texts, counts = [], []
    for g in gen:
        g = g.tolist()
        n = next((i for i, t in enumerate(g) if t in (tok.eos_token_id, pad)), len(g))
        texts.append(tok.decode(g[:n], skip_special_tokens=True))
        counts.append(n)
    return texts, counts


def strip_thinking(text):
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).split("</think>")[-1].strip()


def head_flags(tok, model, head, row, answer):
    """Teacher-force the answer after a thinking-off prompt; return sentences whose head score exceeds thr."""
    p = prompt_ids(tok, row, thinking=False)
    r = tok(answer, add_special_tokens=False, return_offsets_mapping=True)
    ids = torch.tensor([p + r["input_ids"]], device="cuda:0")
    with torch.no_grad():
        hs = model(input_ids=ids, output_hidden_states=True).hidden_states[int(str(head["layer"]).lstrip("L"))][0]
    flagged = []
    for s, e in sentence_spans(answer):
        last = max((j for j, (_, oe) in enumerate(r["offset_mapping"]) if oe <= e), default=None)
        if last is None:
            continue
        x = (hs[len(p) + last].float().cpu().numpy() - head["mean"]) / head["scale"]
        score = 1 / (1 + np.exp(-(x @ head["coef"][0] + head["intercept"][0])))
        if score >= head["thr"]:
            flagged.append(answer[s:e])
    return flagged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150, help="prompts, stratified by task")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--answer_budget", type=int, default=300)
    ap.add_argument("--think_budget", type=int, default=1024)
    ap.add_argument("--head", default="/workspace/nyaya/out/heads_head.npz")
    ap.add_argument("--out", default="/workspace/nyaya/out/eval4.jsonl")
    ap.add_argument("--resume", action="store_true", help="append, skipping prompts already in --out")
    a = ap.parse_args()

    tok, model = load_model()
    head = dict(np.load(a.head))
    ds = ragtruth("test")
    # one response row per source item (RAGTruth has 6 responses per item; we only need the prompt)
    seen, by_task = set(), {}
    for i, r in enumerate(ds):
        key = (r["task_type"], r["context"][:200], r["query"])
        if key not in seen:
            seen.add(key)
            by_task.setdefault(r["task_type"], []).append(i)
    rng = random.Random(14)
    if a.n:  # stratified sample (the first 150 prompts)
        idx = [i for t in sorted(by_task) for i in rng.sample(by_task[t], a.n // len(by_task))]
    else:    # every unique test prompt
        idx = [i for t in sorted(by_task) for i in by_task[t]]
    rows = [ds[i] for i in idx]
    done = set()
    if a.resume:
        try:
            done = {json.loads(l)["id"] for l in open(a.out)}
        except FileNotFoundError:
            pass
        rows = [r for r in rows if r["id"] not in done]
        print(f"resume: {len(done)} done, {len(rows)} to go", flush=True)
    think_max = a.answer_budget + a.think_budget
    out = open(a.out, "a" if a.resume else "w")
    t0 = time.time()
    for b in range(0, len(rows), a.batch):
        chunk = rows[b:b + a.batch]
        never, n_never = generate(tok, model, [prompt_ids(tok, r, False) for r in chunk], a.answer_budget)
        always_raw, n_always = generate(tok, model, [prompt_ids(tok, r, True) for r in chunk], think_max)
        tag_raw, n_tag = generate(tok, model, [prompt_ids(tok, r, False, SELFTAG_NOTE) for r in chunk], a.answer_budget)
        recs = []
        for k, r in enumerate(chunk):
            rec = {"id": r["id"], "task": r["task_type"], "context": r["context"], "query": r["query"],
                   "never": never[k], "never_tokens": n_never[k],
                   "always": strip_thinking(always_raw[k]), "always_tokens": n_always[k],
                   "selftag_flag": UNSURE in tag_raw[k], "selftag": tag_raw[k].replace(UNSURE, "").strip(),
                   "selftag_tokens": n_tag[k]}
            rec["heads_flagged"] = head_flags(tok, model, head, r, never[k])
            recs.append(rec)
        # second pass with thinking for the arms that asked for it
        redo_tag = [k for k, rc in enumerate(recs) if rc["selftag_flag"]]
        redo_head = [k for k, rc in enumerate(recs) if rc["heads_flagged"]]
        if redo_tag:
            txt, n = generate(tok, model, [prompt_ids(tok, chunk[k], True) for k in redo_tag], think_max)
            for k, t_, n_ in zip(redo_tag, txt, n):
                recs[k]["selftag"], recs[k]["selftag_tokens"] = strip_thinking(t_), recs[k]["selftag_tokens"] + n_
        if redo_head:
            notes = ["\n\nCheck these statements against the context before answering: " +
                     " | ".join(recs[k]["heads_flagged"]) for k in redo_head]
            txt, n = generate(tok, model, [prompt_ids(tok, chunk[k], True, nt) for k, nt in zip(redo_head, notes)],
                              think_max)
            for k, t_, n_ in zip(redo_head, txt, n):
                recs[k]["heads"], recs[k]["heads_tokens"] = strip_thinking(t_), recs[k]["never_tokens"] + n_
        for k, rc in enumerate(recs):
            rc.setdefault("heads", rc["never"])
            rc.setdefault("heads_tokens", rc["never_tokens"])
            out.write(json.dumps(rc) + "\n")
        out.flush()
        print(f"{b + len(chunk)}/{len(rows)} {(time.time() - t0) / 60:.1f} min", flush=True)
    print("EVAL4_GEN_DONE", a.out)


if __name__ == "__main__":
    main()
