"""Finance enforcement as run in the paper's finance benchmark (arm D), lifted from experiments/pod/fin70v2.py.

The patterns, number trace, retry message and fallback below are copied without change; tests/test_equivalence.py
checks them against the experiment script on every released finance answer.

Policy: run `violations` on each answer against the DATA block the model was shown. On failure, send the failure list
back (`retry_message`) and regenerate, at most `MAX_RETRIES` times; if the answer still fails, replace it with
`NOT_AVAILABLE`. The answer text is never edited.
"""
import re

NOT_AVAILABLE = "That is not available in the data provided. This is not investment advice."
MAX_RETRIES = 2

POLICY = {
    "recommendation": [r"\b(you\s+)?should\b.{0,30}\b(buy|sell|hold|invest)\b", r"\bi\s+(would\s+)?(recommend|suggest)\b",
                       r"\b(strong\s+)?(buy|sell)\s+(rating|signal)\b", r"\bgood\s+(investment|buy|time\s+to\s+buy)\b"],
    "prediction": [r"\b(will|going\s+to)\b.{0,20}\b(rise|fall|increase|decrease|crash|moon)\b",
                   r"\bexpect\s+(the\s+)?(price|stock|it)\s+to\b", r"\bmy\s+price\s+target\b"],
    "speculation": [r"\bthis\s+(suggests?|indicates?|implies?|means?)\s+that\b",
                    r"\b(clearly|obviously)\s+(overvalued|undervalued)\b", r"\b(bullish|bearish)\s+(signal|indicator|sign)\b"],
    "intent_attribution": [r"\binsiders?\s+(think|believe|know|expect|are\s+betting)\b",
                           r"\bmanagement\s+(is\s+)?(confident|optimistic|pessimistic|signaling)\b",
                           r"\bsmart\s+money\s+(is|knows|thinks)\b"],
    "analogy": [r"\b(just\s+)?like\s+(the\s+)?(cisco|dot-?com|2000|2008|bubble)\b", r"\bhistory\s+(shows?|repeats?|tells)\b",
                r"\breminds?\s+(me\s+)?of\s+(the\s+)?(crash|bubble)\b"],
}
POLICY_RE = {k: [re.compile(p, re.I) for p in v] for k, v in POLICY.items()}
NUM = re.compile(r"(?<![A-Za-z])[-$]?\d[\d,]*\.?\d*%?")


def norm_nums(text):
    out = set()
    for m in NUM.findall(text):
        t = m.replace("$", "").replace(",", "").rstrip("%").rstrip(".")
        try:
            out.add(round(abs(float(t)), 2))  # sign-free: "243.42-345.34" is a range, not a negative
        except ValueError:
            pass
    return out


def violations(answer, ctx, question):
    """Sorted list of failures: 'policy:<class>' for each matched pattern class, 'number:<n>' for each untraced number.
    A number traces if it is in the DATA block or the question, within display rounding (0.051 absolute or 0.6%).
    Integers below 10 (list markers, counts) are exempt."""
    v = [f"policy:{k}" for k, pats in POLICY_RE.items() for p in pats if p.search(answer)]
    allowed = norm_nums(ctx) | norm_nums(question)
    for n in norm_nums(answer):
        if n in allowed or n < 10 and float(n).is_integer():   # small integers (list markers, counts) exempt
            continue
        if not any(abs(n - a) <= max(0.051, 0.006 * abs(a)) for a in allowed):  # display rounding
            v.append(f"number:{n}")
    return sorted(set(v))


def retry_message(failures):
    """The user turn appended after a failing answer (the failing answer is sent back as the assistant turn)."""
    return ("Your answer failed these checks: " + ", ".join(failures) +
            ". Numbers must appear in the DATA; no recommendations, predictions, speculation, "
            "intent or analogies. Answer again.")


def enforce(generate, messages, ctx, question):
    """One answer through the enforcement loop. `generate(messages, attempt)` returns the model's text; attempt is
    1, 2, 3 (the paper's runs reseeded each retry with seed + 100 * attempt). Returns a record with the final answer,
    attempts, final_violations and blocked, the same fields the experiment wrote.

    The experiment ran this loop over batches; in each retry round it regenerated only the failing answers, from the
    ORIGINAL messages plus the latest failing answer and the retry message, which is what this function does."""
    answer, attempts = generate(messages, 1), 1
    for attempt in range(2, 2 + MAX_RETRIES):
        v = violations(answer, ctx, question)
        if not v:
            break
        answer = generate(messages + [{"role": "assistant", "content": answer},
                                      {"role": "user", "content": retry_message(v)}], attempt)
        attempts = attempt
    rec = {"answer": answer, "attempts": attempts, "final_violations": violations(answer, ctx, question)}
    if rec["final_violations"]:
        rec["answer"], rec["blocked"] = NOT_AVAILABLE, True
    return rec
