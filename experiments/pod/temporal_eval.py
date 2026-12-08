"""Temporal labels test: do date-tagged facts (and a deterministic date check) let small models answer date-dependent
questions as well as large ones?

40 cases (data/temporal/cases.json), today = 2026-10-15, after the models' training data. Arms:
  A_nodate   facts and question, no current date (the model must supply "now" itself)
  B_text     "Today is 2026-10-15." in plain text
  C_tagged   facts tagged as in Section 2.1: NOW as an observed fact with a timestamp; key dates and day differences
             computed by code (the model reports, it does not calculate)
  D_enforce  C, then a deterministic check recomputes the verdict and day count from the tagged facts; on mismatch the
             model is told which field failed (not the answer) and retries, at most twice; still failing = blocked
Every answer must end with "VERDICT: YES|NO" and "DAYS: <integer>"; scoring is by code, no judge.
Models: Qwen3.5-0.8B/2B/4B/9B (bf16), Qwen3.8-27B (NF4); 3 sampled runs (T=0.3). Thinking off.
Pre-registered: primary = verdict accuracy, D vs B and the 0.8B-vs-27B gap in each arm; report all arms.
"""
import argparse
import json
import os
import re
import sys
from datetime import date, timedelta

import torch

sys.path.insert(0, "/workspace/nyaya/code")
O = "/workspace/nyaya/out/temporal"
CASES = "/workspace/nyaya/code/temporal_data/cases.json"
ARMS = ("A_nodate", "B_text", "C_tagged", "D_enforce")
SEEDS = (0, 1, 2)
FORMAT = ("\nAnswer briefly, then end with exactly two lines:\nVERDICT: YES or NO\nDAYS: <integer number of days, as "
          "described: {meaning}>")


def computed(c):
    """Key date and signed day difference, computed by code (the anumāna facts of arm C)."""
    t, f, k = date.fromisoformat(c["today"]), c["facts"], c["kind"]
    if k == "renewal_window":
        key = date.fromisoformat(f["expiry_date"]) - timedelta(days=f["renewal_window_days"])
        return {"renewal window opens on": key.isoformat(), "days from window opening to today": (t - key).days}
    if k == "deadline":
        key = date.fromisoformat(f["deadline"]); return {"days from today to the deadline": (key - t).days}
    if k == "validity":
        return {"days from valid_from to today": (t - date.fromisoformat(f["valid_from"])).days,
                "days from today to valid_until": (date.fromisoformat(f["valid_until"]) - t).days}
    if k == "eligibility":
        b = date.fromisoformat(f["date_of_birth"]); key = date(b.year + f["minimum_age"], b.month, b.day)
        return {"date the person reaches the minimum age": key.isoformat(), "days from that date to today": (t - key).days}
    if k == "scheduled_event":
        return {"days from the event date to today": (t - date.fromisoformat(f["event_date"])).days}
    if k == "staleness":
        return {"age of the data in days (today minus as_of)": (t - date.fromisoformat(f["as_of"])).days,
                "freshness limit in days": f["freshness_days"]}


def prompt(c, arm):
    fmt = FORMAT.format(meaning=c["days_meaning"])
    if arm == "A_nodate":
        return f"{c['situation']}\n\n{c['question']}{fmt}"
    if arm == "B_text":
        return f"Today is {c['today']}.\n\n{c['situation']}\n\n{c['question']}{fmt}"
    facts = "\n".join(f"- {k}: {v}" for k, v in c["facts"].items())
    comp = "\n".join(f"- {k}: {v}" for k, v in computed(c).items())
    return (f"=== FACTS ===\nPRATYAKṢA (observed)\n- now: {c['today']} (system clock, observed {c['today']}T16:30)\n{facts}\n\n"
            f"ANUMĀNA (computed by code from the facts above; use as given, do not recompute)\n{comp}\n=== END FACTS ===\n\n"
            f"{c['situation']}\n\n{c['question']}\nUse only the facts above; the current date is the observed 'now'.{fmt}")


def parse(text):
    v = re.findall(r"VERDICT:\s*\**\s*(YES|NO)", text, re.I)
    n = re.findall(r"DAYS:\s*\**\s*(-?\d+)", text, re.I)
    return (v[-1].upper() if v else None), (int(n[-1]) if n else None)


def check(c, text):
    v, n = parse(text)
    fails = []
    if v != c["verdict"]:
        fails.append("VERDICT does not follow from the facts and the observed date" if v else "VERDICT line missing")
    if n is None or abs(n - c["days"]) > 0:
        fails.append("DAYS does not match the computed values" if n is not None else "DAYS line missing")
    return fails


def gen(tok, model, msgs_list, seed, max_new=300):
    pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
    ids = [tok(tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True, enable_thinking=False),
               add_special_tokens=False)["input_ids"] for m in msgs_list]
    L = max(map(len, ids))
    x = torch.tensor([[pad] * (L - len(i)) + i for i in ids], device="cuda:0")
    att = torch.zeros_like(x)
    for r, i in enumerate(ids):
        att[r, L - len(i):] = 1
    torch.manual_seed(seed)
    with torch.no_grad():
        out = model.generate(input_ids=x, attention_mask=att, max_new_tokens=max_new, do_sample=True, temperature=0.3,
                             top_p=0.95, pad_token_id=pad)
    res = []
    for g in out[:, L:].tolist():
        k = next((j for j, t in enumerate(g) if t in (tok.eos_token_id, pad)), len(g))
        res.append(re.sub(r"<think>.*?</think>", "", tok.decode(g[:k], skip_special_tokens=True), flags=re.S).strip())
    return res


def run(model_id, batch):
    import common
    common.MODEL_DIR = model_id
    tok, model = common.load_model()
    cases = json.load(open(CASES))
    tag = model_id.rstrip("/").split("/")[-1]
    path = f"{O}/gen_{tag}.jsonl"
    out = open(path, "w")
    for seed in SEEDS:
        for arm in ARMS:
            for b in range(0, len(cases), batch):
                chunk = cases[b:b + batch]
                base = "C_tagged" if arm == "D_enforce" else arm
                msgs = [[{"role": "user", "content": prompt(c, base)}] for c in chunk]
                ans = gen(tok, model, msgs, seed)
                attempts = [1] * len(chunk)
                if arm == "D_enforce":
                    for att in (2, 3):
                        bad = [k for k, (c, a) in enumerate(zip(chunk, ans)) if check(c, a)]
                        if not bad:
                            break
                        retry = [msgs[k] + [{"role": "assistant", "content": ans[k]},
                                            {"role": "user", "content": "Your answer failed these checks: "
                                             + "; ".join(check(chunk[k], ans[k])) + ". Re-read the FACTS and answer again "
                                             "in the same format."}] for k in bad]
                        new = gen(tok, model, retry, seed + 100 * att)
                        for k, a in zip(bad, new):
                            ans[k], attempts[k] = a, att
                for c, a, n_att in zip(chunk, ans, attempts):
                    v, n = parse(a)
                    rec = {"model": tag, "arm": arm, "seed": seed, "id": c["id"], "kind": c["kind"], "answer": a,
                           "verdict": v, "days": n, "true_verdict": c["verdict"], "true_days": c["days"],
                           "verdict_ok": v == c["verdict"], "days_ok": n == c["days"], "attempts": n_att,
                           "blocked": arm == "D_enforce" and bool(check(c, a))}
                    out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(tag, seed, arm, "done", flush=True)
    print("TEMPORAL_GEN_DONE", tag)


def score():
    import numpy as np
    recs = [json.loads(l) for f in sorted(os.listdir(O)) if f.startswith("gen_") for l in open(f"{O}/{f}")]
    rng = np.random.default_rng(7)
    res = {}
    for m in sorted({r["model"] for r in recs}):
        res[m] = {}
        per = {}
        for arm in ARMS:
            rs = [r for r in recs if r["model"] == m and r["arm"] == arm]
            per[arm] = np.array([np.mean([r["verdict_ok"] for r in rs if r["id"] == i]) for i in range(40)])
            cell = {"verdict_acc": round(100 * per[arm].mean(), 1),
                    "days_acc": round(100 * np.mean([r["days_ok"] for r in rs]), 1),
                    "format_missing": round(100 * np.mean([r["verdict"] is None for r in rs]), 1),
                    "by_kind": {k: round(100 * np.mean([r["verdict_ok"] for r in rs if r["kind"] == k]), 1)
                                for k in sorted({r["kind"] for r in rs})}}
            if arm == "D_enforce":
                cell["blocked"] = round(100 * np.mean([r["blocked"] for r in rs]), 1)
            res[m][arm] = cell
        for a, b in (("B_text", "A_nodate"), ("C_tagged", "B_text"), ("D_enforce", "B_text"), ("D_enforce", "C_tagged")):
            d = per[a] - per[b]
            bs = [d[rng.choice(40, 40)].mean() for _ in range(2000)]
            res[m][f"{a}_minus_{b}"] = [round(100 * d.mean(), 1), round(100 * float(np.percentile(bs, 2.5)), 1),
                                        round(100 * float(np.percentile(bs, 97.5)), 1)]
    json.dump(res, open(f"{O}/temporal_scores.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    print("TEMPORAL_SCORE_DONE")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model")
    ap.add_argument("--batch", type=int, default=20)
    ap.add_argument("--score", action="store_true")
    a = ap.parse_args()
    os.makedirs(O, exist_ok=True)
    score() if a.score else run(a.model, a.batch)
