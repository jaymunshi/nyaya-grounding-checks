"""Temporal check as run in the paper's temporal test (arm D), lifted from experiments/pod/temporal_eval.py.

`computed` (the day differences given to the model as ANUMĀNA facts), `parse`, `check` and the retry message are
copied without change; tests/test_equivalence.py checks them against the experiment script on every released
temporal answer.

Policy: the answer must end with "VERDICT: YES|NO" and "DAYS: <integer>". The check recomputes both from the tagged
facts and the observed date. On mismatch the model is told which field failed (not the answer) and retries, at most
`MAX_RETRIES` times; still failing = blocked, and a blocked answer counts as wrong.
"""
import re
from datetime import date, timedelta

MAX_RETRIES = 2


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


def parse(text):
    v = re.findall(r"VERDICT:\s*\**\s*(YES|NO)", text, re.I)
    n = re.findall(r"DAYS:\s*\**\s*(-?\d+)", text, re.I)
    return (v[-1].upper() if v else None), (int(n[-1]) if n else None)


def check(c, text):
    """Failure list for one answer against case c (needs c['verdict'] and c['days'], as computed by code)."""
    v, n = parse(text)
    fails = []
    if v != c["verdict"]:
        fails.append("VERDICT does not follow from the facts and the observed date" if v else "VERDICT line missing")
    if n is None or abs(n - c["days"]) > 0:
        fails.append("DAYS does not match the computed values" if n is not None else "DAYS line missing")
    return fails


def retry_message(failures):
    """The user turn appended after a failing answer. Note: the failure names say whether the VERDICT line was wrong,
    so on a YES/NO question the retry reveals the verdict (disclosed in the paper)."""
    return "Your answer failed these checks: " + "; ".join(failures) + ". Re-read the FACTS and answer again in the same format."


def enforce(generate, messages, c):
    """One answer through the check loop. `generate(messages, attempt)` returns the model's text. Returns the final
    answer, attempts and blocked, as the experiment recorded them."""
    answer, attempts = generate(messages, 1), 1
    for attempt in range(2, 2 + MAX_RETRIES):
        if not check(c, answer):
            break
        answer = generate(messages + [{"role": "assistant", "content": answer},
                                      {"role": "user", "content": retry_message(check(c, answer))}], attempt)
        attempts = attempt
    return {"answer": answer, "attempts": attempts, "blocked": bool(check(c, answer))}
