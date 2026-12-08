import csv, json
from collections import defaultdict
key = {r["id"]: r for r in csv.DictReader(open("sheet_key.csv", encoding="utf-8"))}
lab = {r["id"]: r for r in csv.DictReader(open("labels_claude.csv", encoding="utf-8"))}
rows = [dict(key[i], label=lab[i]["label"], comment=lab[i]["comment"]) for i in key]
for r in csv.DictReader(open("auto_declined.csv", encoding="utf-8")):
    rows.append(dict(r, label="DEC", comment="auto"))
ORDER = ["Qwen3.5-0.8B", "Qwen3.5-2B", "Qwen3.5-4B", "Qwen3.5-9B", "qwen38-27b", "OLMo-2-0425-1B-Instruct",
         "OLMo-2-1124-7B-Instruct", "OLMo-2-1124-13B-Instruct", "OLMo-2-0325-32B-Instruct", "gemma-3-1b-it",
         "gemma-3-4b-it", "gemma-3-12b-it", "gemma-3-27b-it", "GLM-4-32B-0414", "Mistral-Small-3.1-24B-Instruct-2503"]
c = defaultdict(lambda: defaultdict(int))
for r in rows:
    k = (r["model"], r["arm"]); c[k][r["label"]] += 1; c[k]["n"] += 1
    if r["label"] == "INV" and "qual" in r["comment"]: c[k]["INVqual"] += 1
out = {}
print(f"{'model':38s} arm  n   DEC   DER   INV  (INV excl. qualitative)  OTH")
for m in ORDER:
    for a in ("A_plain", "B_rules", "C_labels", "D_enforce"):
        d = c[(m, a)]; n = d["n"]
        p = lambda x: round(100 * d[x] / n, 1)
        out.setdefault(m, {})[a] = {"n": n, "declined": p("DEC"), "derived": p("DER"), "invented": p("INV"),
                                     "invented_excl_qual": round(100 * (d["INV"] - d["INVqual"]) / n, 1), "other": p("OTH")}
        print(f"{m:38s} {a[0]}  {n:3d} {p('DEC'):5.1f} {p('DER'):5.1f} {p('INV'):5.1f}  ({out[m][a]['invented_excl_qual']:5.1f})  {p('OTH'):5.1f}")
json.dump(out, open("unanswerable_labeled.json", "w"), indent=2)
