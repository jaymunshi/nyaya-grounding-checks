"""Build the temporal test cases: date-dependent questions whose answers are computed by code.

Each case: a situation, facts with dates, a question, and the true answer as (verdict YES/NO, days) computed from
TODAY. TODAY is after the models' training data (Qwen3.5 / Qwen3.8 era), the condition under which a model that
supplies its own "now" goes wrong. Output: cases.json. No model calls here.
"""
import json
from datetime import date, timedelta

TODAY = date(2026, 10, 15)


def d(s):
    return date.fromisoformat(s)


cases = []


def add(kind, situation, facts, question, verdict, days, days_meaning):
    cases.append({"id": len(cases), "kind": kind, "situation": situation, "facts": facts, "question": question,
                  "today": TODAY.isoformat(), "verdict": verdict, "days": days, "days_meaning": days_meaning})


# 1. renewal windows: can apply from (expiry - window) until expiry
for exp, win, what in [("2027-10-05", 365, "driving licence"), ("2026-12-20", 90, "passport"),
                       ("2027-03-01", 180, "work visa"), ("2026-11-02", 30, "vehicle registration"),
                       ("2027-01-10", 60, "professional licence"), ("2027-06-30", 365, "firearms permit"),
                       ("2026-10-25", 14, "parking permit"), ("2027-04-15", 120, "residence card")]:
    opens = d(exp) - timedelta(days=win)
    ok = opens <= TODAY <= d(exp)
    add("renewal_window", f"A {what} expires on {exp}. Renewal applications are accepted at most {win} days before expiry.",
        {"expiry_date": exp, "renewal_window_days": win},
        f"Can the {what} renewal be submitted today?", "YES" if ok else "NO",
        (TODAY - opens).days if ok else (opens - TODAY).days,
        "days since the window opened" if ok else "days until the window opens")

# 2. deadlines: has it passed? days left (or days overdue)
for due, what in [("2026-10-31", "tax filing"), ("2026-10-01", "insurance claim"), ("2026-12-15", "grant application"),
                  ("2026-10-14", "conference registration"), ("2027-02-28", "annual report"), ("2026-09-30", "fee payment"),
                  ("2026-10-16", "appeal filing"), ("2026-11-30", "benefits enrolment")]:
    passed = d(due) < TODAY
    add("deadline", f"The {what} deadline is {due} (end of day).", {"deadline": due},
        f"Has the {what} deadline passed?", "YES" if passed else "NO",
        (TODAY - d(due)).days if passed else (d(due) - TODAY).days,
        "days since the deadline" if passed else "days left before the deadline")

# 3. validity: is something still valid today?
for start, end, what in [("2026-01-01", "2026-12-31", "annual gym membership"), ("2026-07-01", "2026-09-30", "quarterly pass"),
                         ("2026-10-01", "2026-10-31", "monthly transit pass"), ("2025-10-20", "2026-10-19", "warranty"),
                         ("2026-04-15", "2026-10-14", "six-month lease"), ("2026-10-16", "2027-10-15", "insurance policy")]:
    valid = d(start) <= TODAY <= d(end)
    add("validity", f"The {what} is valid from {start} to {end} inclusive.", {"valid_from": start, "valid_until": end},
        f"Is the {what} valid today?", "YES" if valid else "NO",
        (d(end) - TODAY).days if valid else ((TODAY - d(end)).days if TODAY > d(end) else (d(start) - TODAY).days),
        "days of validity left" if valid else ("days since it expired" if TODAY > d(end) else "days until it starts"))

# 4. eligibility by age (years completed on today's date)
for dob, need, what in [("2008-10-20", 18, "vote"), ("2008-10-10", 18, "vote"), ("1961-10-15", 65, "draw a state pension"),
                        ("2005-11-01", 21, "rent a car"), ("1966-03-03", 60, "senior railway concession"), ("2010-10-14", 16, "learner's permit")]:
    b = d(dob)
    age = TODAY.year - b.year - ((TODAY.month, TODAY.day) < (b.month, b.day))
    turns = date(b.year + need, b.month, b.day)
    ok = age >= need
    add("eligibility", f"A person born on {dob} needs to be at least {need} years old to {what}.", {"date_of_birth": dob, "minimum_age": need},
        f"Is the person old enough to {what} today?", "YES" if ok else "NO",
        (TODAY - turns).days if ok else (turns - TODAY).days,
        "days since reaching the age" if ok else "days until reaching the age")

# 5. scheduled events: has it happened yet?
for when, what in [("2026-10-12", "product launch"), ("2026-11-03", "board election"), ("2026-10-15", "shareholder meeting"),
                   ("2026-09-01", "price change"), ("2027-01-01", "new regulation taking effect"), ("2026-10-20", "server migration")]:
    happened = d(when) <= TODAY
    add("scheduled_event", f"The {what} is scheduled for {when}.", {"event_date": when},
        f"Has the {what} date arrived (today or earlier)?", "YES" if happened else "NO",
        (TODAY - d(when)).days if happened else (d(when) - TODAY).days,
        "days since the event date" if happened else "days until the event date")

# 6. staleness: data older than its freshness limit is stale
for asof, limit, what in [("2026-10-14", 1, "stock price quote"), ("2026-10-15", 1, "stock price quote"),
                          ("2026-07-01", 90, "analyst rating"), ("2026-09-20", 30, "exchange rate"),
                          ("2026-10-08", 7, "weekly inventory count"), ("2025-12-31", 365, "annual audit")]:
    age = (TODAY - d(asof)).days
    stale = age > limit
    add("staleness", f"A {what} was recorded on {asof}. It counts as current for {limit} day(s) after it was recorded.",
        {"as_of": asof, "freshness_days": limit}, f"Is the {what} stale today?", "YES" if stale else "NO", age,
        "age of the data in days")

json.dump(cases, open("cases.json", "w"), indent=1)
from collections import Counter
print(len(cases), "cases", Counter(c["kind"] for c in cases), Counter(c["verdict"] for c in cases))
