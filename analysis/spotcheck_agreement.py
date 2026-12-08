"""Human spot check of the AI labels for unanswerable answers. 100 of the 517 AI-labeled answers, drawn with
Python random.Random(100).sample(range(517), 100) (labels/spotcheck_ids.json), labeled by one author blind to model,
arm and the AI label (labels/spotcheck_human.csv). Prints agreement, Cohen's kappa with a case-bootstrap 95% CI
(2,000 resamples, numpy default_rng(7)), the confusion table and every disagreement.
Run from release/: python analysis/spotcheck_agreement.py"""
import csv
import json

import numpy as np

CATS = ["DEC", "DER", "INV", "OTH"]
FULL = {"DECLINED": "DEC", "DERIVED": "DER", "INVENTED": "INV", "OTHER": "OTH"}


def kappa(h, c):
    po = np.mean(h == c)
    pe = sum(np.mean(h == x) * np.mean(c == x) for x in CATS)
    return (po - pe) / (1 - pe)


def main():
    ids = json.load(open("labels/spotcheck_ids.json"))
    ai = {r["id"]: r for r in csv.DictReader(open("labels/labels_claude.csv", encoding="utf-8"))}
    hum = list(csv.DictReader(open("labels/spotcheck_human.csv", encoding="utf-8")))
    assert [int(r["id"]) for r in hum] == ids
    h = np.array([FULL[r["label"]] for r in hum])
    c = np.array([ai[r["id"]]["label"] for r in hum])
    rng = np.random.default_rng(7)
    ks = []
    for _ in range(2000):
        i = rng.choice(len(h), len(h))
        ks.append(kappa(h[i], c[i]))
    lo, hi = np.percentile(ks, [2.5, 97.5])
    print(f"agreement {int(np.sum(h == c))} of {len(h)}; Cohen's kappa {kappa(h, c):.3f} [95% CI {lo:.3f}, {hi:.3f}]")
    print(f"invented yes/no agreement {int(np.sum((h == 'INV') == (c == 'INV')))} of {len(h)}")
    print("confusion, rows = AI, columns = human:", " ".join(CATS))
    for a in CATS:
        print(a, [int(np.sum((c == a) & (h == x))) for x in CATS])
    print("disagreements (item, id, AI label, AI comment, human label, human note):")
    for r, hh, cc in zip(hum, h, c):
        if hh != cc:
            print(r["item"], r["id"], cc, repr(ai[r["id"]]["comment"]), hh, repr(r["note"]))


if __name__ == "__main__":
    main()
