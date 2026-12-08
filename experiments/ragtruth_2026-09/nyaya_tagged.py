"""Nyāya-tagged verdicts from a small LLM, on RAGTruth Data2txt.

Not a yes/no. Each claim is classified into the pramāṇa it violates, or GROUNDED —
the typed-decision shape Nyāya actually uses:

  PRATYAKSA  perception  — a name/place/entity not present in the record
  ANUMANA    inference   — a number, time or derived fact that does not trace to the record
  UPAMANA    comparison  — an attribute asserted with the wrong value/polarity/unit
  SABDA      testimony   — a claim outside what the record can attest
  GROUNDED               — every detail traces to the record

Labels are scored by summed token log-probability (never by a single first token),
so the result is a distribution over tags. A claim is hallucinated when GROUNDED
is not the top tag; a row is hallucinated when any claim is.
"""
import argparse
import json
import math
import re
import time

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

TAGS = {
    "GROUNDED": " GROUNDED",
    "PRATYAKSA": " PRATYAKSA",
    "ANUMANA": " ANUMANA",
    "UPAMANA": " UPAMANA",
    "SABDA": " SABDA",
}

PROMPT = """You audit one claim against a data record using Nyāya pramāṇa categories.

RECORD:
{record}

CLAIM: {claim}

Tag the claim with exactly one category:
PRATYAKSA - names an entity, place or thing that is not in the record
ANUMANA - states a number, time or derived fact that does not trace to the record
UPAMANA - gives an attribute the wrong value, polarity or unit
SABDA - asserts something the record cannot attest
GROUNDED - every detail traces to the record

Category:"""


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


class TagJudge:
    def __init__(self, name):
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16).cuda().eval()
        self.cont = {k: self.tok.encode(v, add_special_tokens=False) for k, v in TAGS.items()}

    def tag(self, record, claim):
        chat = self.tok.apply_chat_template([{"role": "user", "content": PROMPT.format(record=record, claim=claim)}],
                                            add_generation_prompt=True, enable_thinking=False, tokenize=False)
        ids = self.tok(chat, return_tensors="pt").input_ids.cuda()
        lps = {}
        for tag, cont in self.cont.items():
            full = torch.cat([ids, torch.tensor([cont], device="cuda")], dim=1)
            with torch.no_grad():
                lg = torch.log_softmax(self.model(full).logits[0].float(), -1)
            start = ids.shape[1] - 1
            lps[tag] = sum(float(lg[start + i, t]) for i, t in enumerate(cont)) / len(cont)  # length-normalised
        m = max(lps.values())
        e = {k: math.exp(v - m) for k, v in lps.items()}
        z = sum(e.values())
        return {k: v / z for k, v in e.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-1.7B")
    ap.add_argument("--limit", type=int, default=150)
    ap.add_argument("--max-claims", type=int, default=8)
    ap.add_argument("--max-record-chars", type=int, default=6000)
    ap.add_argument("--out", default="nyaya_tagged.json")
    args = ap.parse_args()

    ds = [r for r in load_dataset("wandb/RAGTruth-processed")["test"] if r["task_type"] == "Data2txt"][:args.limit]
    judge = TagJudge(args.model)

    rows, t0 = [], time.perf_counter()
    for i, r in enumerate(ds):
        rec = r["context"][:args.max_record_chars]
        claims = [s.strip() for s in re.split(r"(?<=[.!?])\s+", r["output"]) if len(s.strip()) > 15][:args.max_claims]
        claims = claims or [r["output"]]
        worst_grounded, tags = 1.0, []
        for c in claims:
            p = judge.tag(rec, c)
            worst_grounded = min(worst_grounded, p["GROUNDED"])
            tags.append(max(p, key=p.get))
        rows.append({"id": r["id"], "y": bool(json.loads(r["hallucination_labels"])),
                     "grounded": worst_grounded, "tags": tags,
                     "any_violation": any(t != "GROUNDED" for t in tags)})
        if (i + 1) % 25 == 0:
            print(f"  {i + 1}/{len(ds)}  {(i + 1) / (time.perf_counter() - t0):.2f} rows/s", flush=True)
    json.dump(rows, open(args.out, "w"))

    pos = sum(r["y"] for r in rows)
    print(f"\nNyaya-tagged {args.model}  n={len(rows)}  hallucinated={pos}  base rate {pos / len(rows) * 100:.1f}%")
    from collections import Counter
    c = Counter(t for r in rows for t in r["tags"])
    print("  tag counts:", dict(c))

    def line(name, pred):
        pairs = [(r["y"], pred(r)) for r in rows]
        tp = sum(1 for y, p in pairs if y and p)
        fp = sum(1 for y, p in pairs if not y and p)
        fn = sum(1 for y, p in pairs if y and not p)
        print(f"  {name:34s} bacc {bacc(pairs) * 100:6.2f}  prec {tp / max(1, tp + fp) * 100:5.1f}"
              f"  recall {tp / max(1, tp + fn) * 100:5.1f}  missed {fn:4d}  false alarms {fp:4d}")

    line("any claim tagged a violation", lambda r: r["any_violation"])
    for thr in (0.3, 0.5, 0.7, 0.9):
        line(f"worst claim P(GROUNDED) < {thr}", lambda r, t=thr: r["grounded"] < t)


if __name__ == "__main__":
    main()
