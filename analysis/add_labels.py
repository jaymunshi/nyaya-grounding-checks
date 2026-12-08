import csv, os, sys
# usage: add_labels.py "id:LAB[:comment] id:LAB ..."   LAB in DEC DER INV OTH
path = "labels_claude.csv"
new = not os.path.exists(path)
have = set()
if not new:
    have = {r["id"] for r in csv.DictReader(open(path, encoding="utf-8"))}
with open(path, "a", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    if new:
        w.writerow(["id", "label", "comment"])
    n = 0
    for tok in sys.argv[1].split():
        p = tok.split(":")
        assert p[1] in ("DEC", "DER", "INV", "OTH"), tok
        if p[0] in have:
            raise SystemExit("duplicate " + p[0])
        w.writerow([p[0], p[1], p[2] if len(p) > 2 else ""]); n += 1
print("added", n)
