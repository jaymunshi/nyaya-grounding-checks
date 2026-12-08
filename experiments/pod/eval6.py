"""Nyāya at the input layer: does giving the model a pramāṇa-typed fact list (instead of the raw record) reduce
hallucination on RAGTruth data-to-text?

Every unique Data2txt test prompt (the Yelp business records). Four arms, 2x2:
  raw          the original record, as RAGTruth gives it
  raw_rules    the original record + grounding rules
  nyaya        the same record rendered as typed facts:
                 PRATYAKṢA  observed fields, every yes/no attribute spelled out (upamāna: a No stays a No)
                 ANUMĀNA    values computed by code beforehand (review count, mean review stars, review date range)
                 ŚABDA      reviews as attributed testimony, not facts
  nyaya_rules  typed facts + the same grounding rules
All arms: Qwen3.8-27B (NF4), thinking off, greedy, batch 8 (one batch mode for every arm), 300 tokens.
Judged against the ORIGINAL record in every arm: prompted 27B rule verifier (AUROC 0.871 on Data2txt, Table 8),
HHEM-2.1, and the Nyāya record checks. Pre-registered primary comparison: nyaya_rules vs raw_rules on the 27B judge's
hallucination rate (input structure, rules held fixed); paired bootstrap over prompts.
"""
import ast
import json
import random

import numpy as np
import torch

import nyaya_prompt as npm
from common import SYSTEM, load_model, ragtruth
from eval4 import generate
from hhem_patch import load_hhem
from nyaya_checks import run_row
from verify600 import RECORD_PROMPT

RULES = ("\n\nRules: use only the facts given. State yes/no attributes exactly as given and never turn a No into a "
         "Yes. Attribute opinions to the reviewers who gave them. Do not add facts that are not listed. Do not compute "
         "new numbers; use the values provided.")
ARMS = ("raw", "raw_rules", "nyaya", "nyaya_rules")


def yn(v):
    return "Yes" if v is True else "No" if v is False else str(v)


def hhmm(t):
    try:
        a, b = t.split("-")
        f = lambda x: "%d:%02d" % tuple(int(p) for p in x.split(":"))  # noqa: E731
        return f"{f(a)}-{f(b)}"
    except Exception:  # noqa: BLE001  keep malformed hours verbatim
        return t


def render_nyaya(ctx):
    try:
        d = ast.literal_eval(ctx[ctx.index("{"):ctx.rindex("}") + 1])  # RAGTruth appends "Overview:"
    except Exception:  # noqa: BLE001  unparseable record: fall back to raw
        return None
    out = ["PRATYAKṢA (observed facts from the record)"]
    for k, label in (("name", "Name"), ("address", "Address"), ("city", "City"), ("state", "State"),
                     ("categories", "Categories")):
        if d.get(k):
            out.append(f"- {label}: {d[k]}")
    if d.get("business_stars") is not None:
        out.append(f"- Business rating: {d['business_stars']} out of 5 stars")
    if d.get("hours"):
        out.append("- Hours: " + "; ".join(f"{day} {hhmm(t)}" for day, t in d["hours"].items()))
    for k, v in (d.get("attributes") or {}).items():
        if isinstance(v, dict):
            out.append(f"- {k}: " + ", ".join(f"{kk}: {yn(vv)}" for kk, vv in v.items()))
        else:
            out.append(f"- {k}: {yn(v)}")
    reviews = d.get("review_info") or []
    if reviews:
        stars = [r["review_stars"] for r in reviews if r.get("review_stars") is not None]
        dates = sorted(str(r.get("review_date", ""))[:10] for r in reviews if r.get("review_date"))
        out.append("\nANUMĀNA (computed by code from the record; use as given)")
        out.append(f"- Number of reviews provided: {len(reviews)}")
        if stars:
            out.append(f"- Mean star rating of these reviews: {np.mean(stars):.1f} (individual: "
                       + ", ".join(str(s) for s in stars) + ")")
        if dates:
            out.append(f"- Review dates range from {dates[0]} to {dates[-1]}")
        out.append("\nŚABDA (testimony: individual reviewers' opinions, to be attributed, not stated as fact)")
        for i, r in enumerate(reviews, 1):
            out.append(f"- Review {i} ({r.get('review_stars')} stars, {str(r.get('review_date', ''))[:10]}): "
                       f"{r.get('review_text', '').strip()}")
    out.append("\nAnything not listed above is unknown.")
    return "\n".join(out)


def prompt_ids(tok, ctx, query, rules):
    user = f"Context:\n{ctx}\n\n{query}" + (RULES if rules else "")
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    text = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    return tok(text, add_special_tokens=False)["input_ids"]


def boot(a, b, n=1000):
    rng = np.random.default_rng(7)
    d = [a[s].mean() - b[s].mean() for s in (rng.choice(len(a), len(a)) for _ in range(n))]
    return [round(100 * (a.mean() - b.mean()), 2), round(100 * float(np.percentile(d, 2.5)), 2),
            round(100 * float(np.percentile(d, 97.5)), 2)]


def main():
    tok, model = load_model()
    ds = ragtruth("test")
    seen, rows = set(), []
    for r in ds:
        if r["task_type"] == "Data2txt" and (r["context"][:200], r["query"]) not in seen:
            seen.add((r["context"][:200], r["query"])); rows.append(r)
    recs = []
    for r in rows:
        ny = render_nyaya(r["context"])
        if ny is None:
            continue
        recs.append({"id": r["id"], "context": r["context"], "query": r["query"], "nyaya_context": ny})
    print(f"{len(recs)} Data2txt prompts ({len(rows) - len(recs)} unparseable, skipped)", flush=True)
    for arm in ARMS:
        ctxkey = "nyaya_context" if arm.startswith("nyaya") else "context"
        for b in range(0, len(recs), 8):
            chunk = recs[b:b + 8]
            txt, n = generate(tok, model, [prompt_ids(tok, c[ctxkey], c["query"], arm.endswith("rules")) for c in chunk], 300)
            for c, t, k in zip(chunk, txt, n):
                c[arm], c[f"{arm}_tokens"] = t, k
        print(f"generated {arm}", flush=True)
    with open("/workspace/nyaya/out/eval6.jsonl", "w") as f:
        for c in recs:
            f.write(json.dumps(c) + "\n")

    # judges, all against the original record
    j = object.__new__(npm.Judge)
    j.tok, j.model = tok, model
    j.cont = {k: tok.encode(v, add_special_tokens=False) for k, v in npm.LABELS.items()}
    npm.PROMPT = RECORD_PROMPT
    for c in recs:
        for arm in ARMS:
            c[f"{arm}_p_grounded"] = j.score(c["context"][:6000], c[arm])
            c[f"{arm}_nyaya_fail"] = bool(run_row(c["context"], c[arm], ["numbers", "vocabulary", "polarity"]))
    del model
    torch.cuda.empty_cache()
    hh = load_hhem().to("cuda:0")
    for arm in ARMS:
        for i in range(0, len(recs), 16):
            for c, s in zip(recs[i:i + 16], hh.predict([(c["context"], c[arm]) for c in recs[i:i + 16]])):
                c[f"{arm}_hhem"] = float(s)
    with open("/workspace/nyaya/out/eval6.jsonl", "w") as f:
        for c in recs:
            f.write(json.dumps(c) + "\n")

    res = {"n": len(recs), "arms": {}}
    H = {arm: np.array([c[f"{arm}_p_grounded"] < 0.5 for c in recs]) for arm in ARMS}
    for arm in ARMS:
        hh_ = np.array([c[f"{arm}_hhem"] < 0.5 for c in recs])
        ny_ = np.array([c[f"{arm}_nyaya_fail"] for c in recs])
        res["arms"][arm] = {"judge27_halluc": round(100 * H[arm].mean(), 2), "hhem_halluc": round(100 * hh_.mean(), 2),
                            "nyaya_check_fail": round(100 * ny_.mean(), 2),
                            "mean_chars": round(float(np.mean([len(c[arm]) for c in recs])), 1),
                            "judge27_delta_vs_raw": boot(H[arm], H["raw"])}
    res["primary_nyaya_rules_vs_raw_rules"] = boot(H["nyaya_rules"], H["raw_rules"])
    res["structure_without_rules_nyaya_vs_raw"] = boot(H["nyaya"], H["raw"])
    json.dump(res, open("/workspace/nyaya/out/eval6_scores.json", "w"), indent=2)
    print(json.dumps(res, indent=2))
    print("EVAL6_DONE")


if __name__ == "__main__":
    main()
