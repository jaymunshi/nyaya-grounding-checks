"""Blinded labeling sheet for unanswerable finance answers. Arm A: all answers. Arms B-D: only answers the
phrase check does not clearly mark as declines, or that contain a number absent from the data (the rest are
auto-labeled DECLINED and listed in auto_declined.csv for audit). Model/arm hidden behind a random id."""
import csv, json, random, re, sys
sys.path.insert(0, ".")
import correctness as c
EXT = re.compile(c.DECLINE.pattern + r"|cannot be (?:calculated|determined|computed)|not possible|no information|"
                 r"not (?:listed|specified)", re.I)
rows, auto = [], []
for src, fam in (("../../fin70v2/judged.jsonl", "qwen"), ("../out/fin70v2/judged.jsonl", "cross")):
    for l in open(src, encoding="utf-8"):
        r = json.loads(l)
        if r["i"] not in c.UNANSWERABLE:
            continue
        extra = sorted(n for n in c.nums(r["answer"]) - c.nums(r["context"]) if n >= 10 or not float(n).is_integer())
        rec = {"model": r["model"], "arm": r["arm"], "seed": r["seed"], "i": r["i"], "answer": r["answer"],
               "context": r["context"], "q": None}
        if r["arm"] != "A_plain" and EXT.search(r["answer"]) and not extra:
            auto.append(rec)
        else:
            rows.append(rec)
qs = {q["i"]: q["question"] for q in json.load(open("../../../data/fin70v2/questions.json", encoding="utf-8"))}
random.Random(20261020).shuffle(rows)
with open("sheet_blind.jsonl", "w", encoding="utf-8") as f, open("sheet_key.csv", "w", newline="", encoding="utf-8") as k:
    w = csv.writer(k); w.writerow(["id", "model", "arm", "seed", "i"])
    for n, r in enumerate(rows):
        f.write(json.dumps({"id": n, "question": qs[r["i"]], "data": r["context"], "answer": r["answer"]}, ensure_ascii=False) + "\n")
        w.writerow([n, r["model"], r["arm"], r["seed"], r["i"]])
with open("auto_declined.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f); w.writerow(["model", "arm", "seed", "i", "answer"])
    for r in auto:
        w.writerow([r["model"], r["arm"], r["seed"], r["i"], r["answer"]])
print("to label:", len(rows), "| auto-declined (rules arms):", len(auto))
