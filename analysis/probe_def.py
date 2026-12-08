import json, re, sys
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import correctness as c
recs = [json.loads(l) for l in open("results/finance/qwen/judged.jsonl", encoding="utf-8")]
V = {"na_only": re.compile(r"not available", re.I),
     "na_or_nodata": re.compile(r"not available|no data", re.I),
     "na_unavail": re.compile(r"not available|unavailable|no data|not provided", re.I),
     "broad": c.DECLINE}
for name, rx in V.items():
    out = []
    for m in sorted({r["model"] for r in recs}):
        row = []
        for arm in ("A_plain", "B_rules", "C_labels", "D_enforce"):
            d = [bool(rx.search(r["answer"])) for r in recs if r["model"] == m and r["arm"] == arm and r["i"] in c.UNANSWERABLE]
            row.append(round(100 * sum(d) / len(d), 1))
        out.append(f"{m[-4:]}:{row}")
    print(name, " ".join(out))
