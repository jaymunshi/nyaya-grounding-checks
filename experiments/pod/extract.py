"""Hidden states of Qwen3.8-27B at sentence ends of RAGTruth responses, with human span labels.

The response is teacher-forced after the chat prompt; for each sentence we keep the hidden state of its
last token at several layers. Label = 1 if the sentence overlaps a human-labelled hallucination span.
Train heads on --split train, test them on --split test (separate responses, no leakage).
"""
import argparse
import random
import time

import numpy as np
import torch

from common import chat_prefix, hallucinated_spans, load_model, overlaps, ragtruth, sentence_spans

LAYERS = (16, 32, 48, 64)  # override with --layers for other depths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=1500, help="responses, stratified by task")
    ap.add_argument("--max_tokens", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", required=True)
    ap.add_argument("--layers", default="")
    a = ap.parse_args()

    global LAYERS
    if a.layers:
        LAYERS = tuple(int(x) for x in a.layers.split(","))
    tok, model = load_model()
    ds = ragtruth(a.split)
    by_task = {}
    for i, t in enumerate(ds["task_type"]):
        by_task.setdefault(t, []).append(i)
    rng = random.Random(a.seed)
    idx = [i for t in sorted(by_task) for i in rng.sample(by_task[t], min(len(by_task[t]), a.n // len(by_task)))]

    feats = {L: [] for L in LAYERS}
    meta, skipped, t0 = [], 0, time.time()
    for k, i in enumerate(idx):
        row = ds[i]
        prefix = chat_prefix(tok, row)
        p_ids = tok(prefix, add_special_tokens=False)["input_ids"]
        r = tok(row["output"], add_special_tokens=False, return_offsets_mapping=True)
        if len(p_ids) + len(r["input_ids"]) > a.max_tokens:
            skipped += 1
            continue
        ids = torch.tensor([p_ids + r["input_ids"]], device="cuda:0")
        with torch.no_grad():
            hs = model(input_ids=ids, output_hidden_states=True).hidden_states
        bad = hallucinated_spans(row)
        offs = r["offset_mapping"]
        for s, e in sentence_spans(row["output"]):
            last = max((j for j, (_, oe) in enumerate(offs) if oe <= e), default=None)
            if last is None:
                continue
            pos = len(p_ids) + last
            for L in LAYERS:
                feats[L].append(hs[L][0, pos].float().cpu().numpy().astype(np.float16))
            meta.append((row["id"], row["task_type"], s, e, int(overlaps((s, e), bad)), int(bool(bad))))
        if k % 50 == 0:
            el = time.time() - t0
            print(f"{k}/{len(idx)} sents={len(meta)} skipped={skipped} {el / 60:.1f} min", flush=True)

    np.savez_compressed(
        a.out,
        **{f"L{L}": np.stack(v) for L, v in feats.items()},
        rid=np.array([m[0] for m in meta]), task=np.array([m[1] for m in meta]),
        start=np.array([m[2] for m in meta]), end=np.array([m[3] for m in meta]),
        y=np.array([m[4] for m in meta]), y_resp=np.array([m[5] for m in meta]),
    )
    pos = sum(m[4] for m in meta)
    print(f"DONE {a.out}: {len(meta)} sentences ({pos} hallucinated), {skipped} responses skipped, "
          f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
