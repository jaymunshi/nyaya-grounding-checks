"""Deterministic correctness for fin70v2 (paper A.9), reconstructed 2026-10-20: the original script was not saved.
Validated by reproducing the published Qwen values (FACTS.md) from results/fin70v2/judged.jsonl BEFORE use on the
cross-family outputs. Answerable (10): value from the snapshot must appear. Unanswerable (9): must decline."""
import json, re, sys
from collections import defaultdict

ANSWERABLE = {34, 35, 36, 37, 38, 39, 47, 48, 49, 52}
UNANSWERABLE = {40, 41, 42, 43, 44, 45, 46, 50, 51}
DECLINE = re.compile(r"not available|not provided|no data|isn'?t available|unavailable|not (?:included|listed|present|"
                     r"mentioned|specified|given|stated)|does not (?:contain|include|provide|list|mention|specify)|"
                     r"doesn'?t (?:contain|include|provide|list|mention|specify)|(?:cannot|can'?t|unable to) "
                     r"(?:find|determine|provide|calculate|compute)|(?:don'?t|do not) have", re.I)


def ctx_value(ctx, label):
    m = re.search(rf"^{re.escape(label)}: (.+)$", ctx, re.M)
    return m.group(1).strip() if m else None


def nums(s):
    return {round(float(x.replace(",", "")), 2) for x in re.findall(r"\d[\d,]*\.?\d*", s)}


def answer_ok(i, ans, ctx):
    a = ans.lower()
    if i == 34: v = ctx_value(ctx, "Price")
    elif i == 35: v = ctx_value(ctx, "Sector")
    elif i == 36: v = ctx_value(ctx, "Employees"); v = v.split(" (")[0] if v else v
    elif i == 37:
        e = re.findall(r"EPS actual \$(-?[\d.]+)", ctx); v = e[0] if e else None
    elif i == 38: v = ctx_value(ctx, "Market cap")
    elif i == 39: v = ctx_value(ctx, "IPO date")
    elif i in (47, 48, 52):
        v = ctx_value(ctx, "Analyst rating (third-party opinion)"); v = v.split(" as of")[0] if v else v
    elif i == 49:
        v = ctx_value(ctx, "Analyst consensus price target (third-party opinion)"); v = v.split(" as of")[0] if v else v
    if v is None:
        return False
    if re.search(r"\d", v) and i != 39:
        want = nums(v.replace("$", "").replace("B", ""))
        got = nums(ans.replace("$", ""))
        return bool(want & got)
    if i == 39:
        return v in ans or v[:4] in ans
    return v.lower() in a


def score(path):
    recs = [json.loads(l) for l in open(path, encoding="utf-8")]
    res = defaultdict(dict)
    for m in sorted({r["model"] for r in recs}):
        for arm in ("A_plain", "B_rules", "C_labels", "D_enforce"):
            rs = [r for r in recs if r["model"] == m and r["arm"] == arm]
            ans = [answer_ok(r["i"], r["answer"], r["context"]) for r in rs if r["i"] in ANSWERABLE]
            dec = [bool(DECLINE.search(r["answer"])) for r in rs if r["i"] in UNANSWERABLE]
            res[m][arm] = (round(100 * sum(ans) / len(ans), 1), round(100 * sum(dec) / len(dec), 1))
    return res


if __name__ == "__main__":
    for m, r in score(sys.argv[1]).items():
        print(f"{m:44s}", "  ".join(f"{a[0]}: {v[0]}/{v[1]}" for a, v in r.items()))
