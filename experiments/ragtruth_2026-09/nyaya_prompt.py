"""Nyāya-prompted small LLM as a hallucination checker, on RAGTruth Data2txt.

The model never writes prose. Two label continuations are scored by summed token
log-probability and normalised against each other, which avoids the trap of
reading a single first token (models spell "SUPPORTED" as "S" + "UPPORTED").

--level row       one judgement per response
--level sentence  judge each sentence, row scores as its worst sentence
"""
import argparse
import json
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

PROMPT = """You verify text against a data record, following strict grounding rules:
- every name, number, time and attribute in the text must appear in the record
- the text may not add anything absent from the record
- the text may not contradict any field of the record

RECORD:
{record}

TEXT: {text}

Verdict (one word, SUPPORTED or CONTRADICTED):"""

LABELS = {"grounded": " SUPPORTED", "hallucinated": " CONTRADICTED"}


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


class Judge:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in LABELS.items()}

    def score(self, record, text):
        """P(grounded) from the two label continuations."""
        chat = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(record=record, text=text)}],
                                            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        prompt_ids = self.tok(chat, return_tensors="pt").input_ids.cuda()
        totals = {}
        for label, cont in self.cont.items():
            ids = torch.cat([prompt_ids, torch.tensor([cont], device="cuda")], dim=1)
            with torch.no_grad():
                logits = self.model(ids).logits[0]
            lp = torch.log_softmax(logits.float(), -1)
            start = prompt_ids.shape[1] - 1
            totals[label] = sum(float(lp[start + i, t]) for i, t in enumerate(cont))
        g, h = totals["grounded"], totals["hallucinated"]
        m = max(g, h)
        import math
        return math.exp(g - m) / (math.exp(g - m) + math.exp(h - m))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--level", default="row", choices=["row", "sentence"])
    ap.add_argument("--max-sentences", type=int, default=8)
    ap.add_argument("--max-record-chars", type=int, default=6000)
    ap.add_argument("--out", default="nyaya_prompt.json")
    args = ap.parse_args()

    ds = [r for r in load_dataset("wandb/RAGTruth-processed")["test"] if r["task_type"] == "Data2txt"]
    if args.limit:
        ds = ds[:args.limit]
    judge = Judge(args.model)

    rows, t0 = [], time.perf_counter()
    for i, r in enumerate(ds):
        rec = r["context"][:args.max_record_chars]
        if args.level == "row":
            g = judge.score(rec, r["output"])
        else:
            sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["output"]) if len(s.strip()) > 15]
            sents = sents[:args.max_sentences] or [r["output"]]
            g = min(judge.score(rec, s) for s in sents)
        rows.append({"id": r["id"], "y": bool(json.loads(r["hallucination_labels"])), "grounded": g})
        if (i + 1) % 50 == 0:
            print(f"  {i + 1}/{len(ds)}  {(i + 1) / (time.perf_counter() - t0):.1f} rows/s", flush=True)
    json.dump(rows, open(args.out, "w"))

    pos = sum(r["y"] for r in rows)
    print(f"\nNyaya-prompted {args.model} [{args.level}]  n={len(rows)}  hallucinated={pos}"
          f"  base rate {pos / len(rows) * 100:.1f}%")
    scores = sorted(r["grounded"] for r in rows)
    print(f"  score spread: min {scores[0]:.3f}  p25 {scores[len(scores) // 4]:.3f}"
          f"  median {scores[len(scores) // 2]:.3f}  max {scores[-1]:.3f}")
    for thr in (0.1, 0.3, 0.5, 0.7, 0.9):
        pairs = [(r["y"], r["grounded"] < thr) for r in rows]
        tp = sum(1 for y, p in pairs if y and p)
        fp = sum(1 for y, p in pairs if not y and p)
        fn = sum(1 for y, p in pairs if y and not p)
        print(f"  thr {thr:.2f}  bacc {bacc(pairs) * 100:6.2f}  prec {tp / max(1, tp + fp) * 100:5.1f}"
              f"  recall {tp / max(1, tp + fn) * 100:5.1f}  missed {fn:4d}  false alarms {fp:4d}")


if __name__ == "__main__":
    main()
