"""With Nyāya vs without, on the RAGTruth Data2txt subset.

Reads HHEM per-row scores (hhem_full.json) and runs the deterministic checks on
the same rows. A row is called hallucinated if HHEM's score is below threshold
OR (in the combined arm) any enabled check fires.
"""
import argparse
import json

from datasets import load_dataset

from nyaya_checks import run_row


def bacc(pairs):
    pos = [p for y, p in pairs if y]
    neg = [p for y, p in pairs if not y]
    if not pos or not neg:
        return float("nan")
    return 0.5 * (sum(pos) / len(pos) + sum(1 for p in neg if not p) / len(neg))


def stats(rows, pred):
    pairs = [(r["y"], pred(r)) for r in rows]
    tp = sum(1 for y, p in pairs if y and p)
    fp = sum(1 for y, p in pairs if not y and p)
    fn = sum(1 for y, p in pairs if y and not p)
    prec = tp / max(1, tp + fp)
    rec = tp / max(1, tp + fn)
    return bacc(pairs) * 100, prec * 100, rec * 100, fn, fp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hhem", default="hhem_full.json")
    ap.add_argument("--checks", default="polarity,numbers")
    ap.add_argument("--mode", default="truncated", choices=["truncated", "chunked"])
    args = ap.parse_args()

    hhem = {r["id"]: r for r in json.load(open(args.hhem))}
    ds = [r for r in load_dataset("wandb/RAGTruth-processed")["test"] if r["task_type"] == "Data2txt"]
    enabled = args.checks.split(",")

    rows = []
    for r in ds:
        h = hhem.get(r["id"])
        if not h:
            continue
        fired = run_row(r["context"], r["output"], enabled)
        rows.append({"y": bool(json.loads(r["hallucination_labels"])), "hhem": h[args.mode], "fired": fired})

    print(f"RAGTruth Data2txt  n={len(rows)}  hallucinated={sum(r['y'] for r in rows)}"
          f"  (base rate {sum(r['y'] for r in rows) / len(rows) * 100:.1f}%)")
    print(f"HHEM mode: {args.mode}   checks: {','.join(enabled)}\n")
    print(f"  {'arm':38s} {'bacc':>6s} {'prec':>6s} {'recall':>7s} {'missed':>7s} {'false alarms':>13s}")

    def row(name, pred):
        b, p, r_, fn, fp = stats(rows, pred)
        print(f"  {name:38s} {b:6.2f} {p:6.1f} {r_:7.1f} {fn:7d} {fp:13d}")

    for thr in (0.5, 0.35, 0.75):
        row(f"HHEM alone (thr {thr})", lambda r, t=thr: r["hhem"] < t)
    row("Nyaya checks alone", lambda r: bool(r["fired"]))
    for name in enabled:
        row(f"  check: {name}", lambda r, n=name: n in r["fired"])
    for thr in (0.5, 0.35, 0.75):
        row(f"HHEM (thr {thr}) + Nyaya", lambda r, t=thr: r["hhem"] < t or bool(r["fired"]))

    # what each arm uniquely catches
    hm = [r for r in rows if r["y"] and r["hhem"] >= 0.5]
    print(f"\n  HHEM misses {len(hm)} hallucinated rows; Nyaya catches {sum(1 for r in hm if r['fired'])} of them")
    nm = [r for r in rows if r["y"] and not r["fired"]]
    print(f"  Nyaya misses {len(nm)}; HHEM catches {sum(1 for r in nm if r['hhem'] < 0.5)} of them")


if __name__ == "__main__":
    main()
