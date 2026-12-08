# Prompts in `experiments/pod/temporal_eval.py`

Copied unchanged from the script as run: FORMAT, computed, prompt, check, run.

```python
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


def check(c, text):
    v, n = parse(text)
    fails = []
    if v != c["verdict"]:
        fails.append("VERDICT does not follow from the facts and the observed date" if v else "VERDICT line missing")
    if n is None or abs(n - c["days"]) > 0:
        fails.append("DAYS does not match the computed values" if n is not None else "DAYS line missing")
    return fails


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
```
