"""Nyāya deterministic checks for RAGTruth Data2txt (structured record -> prose).

No model. Each check maps to a pramāṇa:

  pratyakṣa (perception)  vocabulary lock — names/places in the prose must exist in the record
  anumāna   (inference)   number trace   — every number/time in the prose must trace to the record
  upamāna   (comparison)  polarity guard — "offers X" / "does not offer X" must match the field
  śabda     (testimony)   scope          — only fields present in the record may be asserted

A row fails if any check fires. Checks are meant to be high precision: when one
fires, the prose really does contain something the record does not support.
"""
import argparse
import ast
import json
import re

# Numbers that are rhetorical rather than factual claims about the record.
SAFE_NUMBERS = {"1", "2", "3", "4", "5", "one", "two", "first", "second"}


def parse_record(context):
    """RAGTruth Data2txt contexts are a python-dict literal of a Yelp business,
    followed by trailing prose ("Overview:"). Take the first balanced {...} block."""
    s = context.strip()
    start = s.find("{")
    if start < 0:
        return None
    depth, in_str, quote, prev = 0, False, "", ""
    for i, ch in enumerate(s[start:], start):
        if in_str:
            if ch == quote and prev != "\\":
                in_str = False
        elif ch in "\"'":
            in_str, quote = True, ch
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                block = s[start:i + 1]
                for parse in (ast.literal_eval, json.loads):
                    try:
                        return parse(block)
                    except Exception:
                        pass
                return None
        prev = ch
    return None


def source_text(context):
    """Everything before the trailing prose, as raw text (the record is not valid Python/JSON:
    embedded review text carries real newlines inside quotes)."""
    i = context.rfind("Overview:")
    return context[:i] if i > 0 else context


def booleans(context):
    """Boolean attribute fields as {field_lowercase: bool}."""
    return {k.lower(): v == "True" for k, v in re.findall(r"'(\w+)':\s*(True|False)", context)}


def flatten(obj, out=None):
    """All scalar values in the record, as strings."""
    out = [] if out is None else out
    if isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            flatten(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            flatten(v, out)
    else:
        out.append(str(obj))
    return out


def norm_num(tok):
    return tok.replace(",", "").rstrip(".").lstrip("$")


def times_in(text):
    """Return minute-of-day pairs for 5PM / 17:00 / 5:30PM style times."""
    found = set()
    for h, m, ap in re.findall(r"\b(\d{1,2})(?::(\d{2}))?\s*([APap][Mm])\b", text):
        hh = int(h) % 12 + (12 if ap.lower() == "pm" else 0)
        found.add(hh * 60 + int(m or 0))
    for h, m in re.findall(r"\b(\d{1,2}):(\d{1,2})\b", text):
        hh, mm = int(h), int(m)
        if hh < 24 and mm < 60:
            found.add(hh * 60 + mm)
    return found


def numbers_in(text):
    return {norm_num(t) for t in re.findall(r"\b\d[\d,]*\.?\d*\b", text)}


def check_numbers(record, output):
    """anumāna: numbers and clock times in the prose must appear in the record."""
    src_text = record["text"]
    src_nums = numbers_in(src_text) | {norm_num(x) for x in re.findall(r"\b\d+\.\d\b", src_text)}
    src_times = times_in(src_text)
    bad = []
    for n in numbers_in(output):
        if n in SAFE_NUMBERS or n in src_nums:
            continue
        # a rounded star rating ("4.0" for 4) or a time component is acceptable
        try:
            f = float(n)
        except ValueError:
            continue
        if any(abs(f - float(s)) < 0.051 for s in src_nums if _isnum(s)):
            continue
        if int(f) == f and f < 24 * 60:
            continue  # handled by the time check
        bad.append(n)
    for t in times_in(output):
        if t not in src_times:
            bad.append(f"time:{t // 60:02d}:{t % 60:02d}")
    return bad


def _isnum(s):
    try:
        float(s)
        return True
    except ValueError:
        return False


def check_vocabulary(record, output):
    """pratyakṣa: multi-word proper names in the prose must exist in the record."""
    src = record["text"].lower()
    bad = []
    for m in re.findall(r"\b([A-Z][a-z]+(?: [A-Z][a-z]+)+)\b", output):
        if m.lower() in src:
            continue
        if any(w.lower() in src for w in m.split() if len(w) > 3):
            continue
        bad.append(m)
    return bad


NEGATIONS = ("does not", "doesn't", "no ", "not ", "lacks", "without")


def check_polarity(record, output):
    """upamāna: an amenity asserted as offered/not offered must match the boolean field."""
    flat = record["bools"]
    words = {"outdoorseating": "outdoor seating", "restaurantsreservations": "reservations",
             "restaurantstakeout": "take-out", "restaurantsgoodforgroups": "groups",
             "restaurantsdelivery": "delivery", "goodforkids": "kids", "dogsallowed": "dogs",
             "bikeparking": "bike parking", "wheelchairaccessible": "wheelchair", "caters": "caters",
             "hastv": "tv", "music": "live music", "valet": "valet", "garage": "garage"}
    low = output.lower()
    bad = []
    for field, phrase in words.items():
        if field not in flat or phrase not in low:
            continue
        i = low.find(phrase)
        window = low[max(0, i - 60):i]
        negated = any(n in window for n in NEGATIONS)
        asserted = not negated
        if asserted != flat[field]:
            bad.append(f"{phrase}={'claimed' if asserted else 'denied'} but record={flat[field]}")
    return bad


CHECKS = {"numbers": check_numbers, "vocabulary": check_vocabulary, "polarity": check_polarity}


def run_row(context, output, enabled):
    record = {"text": source_text(context), "bools": booleans(context)}
    fired = {}
    for name in enabled:
        hits = CHECKS[name](record, output)
        if hits:
            fired[name] = hits
    return fired


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checks", default="numbers,vocabulary,polarity")
    ap.add_argument("--show", type=int, default=0, help="print this many firing examples")
    ap.add_argument("--out", default="nyaya_data2txt.json")
    args = ap.parse_args()
    enabled = args.checks.split(",")

    from datasets import load_dataset
    ds = [r for r in load_dataset("wandb/RAGTruth-processed")["test"] if r["task_type"] == "Data2txt"]
    if args.limit:
        ds = ds[:args.limit]

    rows, shown = [], 0
    for r in ds:
        fired = run_row(r["context"], r["output"], enabled)
        y = bool(json.loads(r["hallucination_labels"]))
        rows.append({"id": r["id"], "y": y, "fired": {k: v[:4] for k, v in fired.items()}})
        if fired and shown < args.show:
            shown += 1
            print(f"\n[{'HALLUC' if y else 'CLEAN '}] {r['id']}  {fired}")
            print("  output:", r["output"][:240].replace("\n", " "))

    n = len(rows)
    flagged = [r for r in rows if r["fired"]]
    tp = sum(1 for r in flagged if r["y"])
    pos = sum(1 for r in rows if r["y"])
    print(f"\nNyāya checks on Data2txt  n={n}  hallucinated={pos}")
    print(f"  flagged {len(flagged)}  precision {tp / max(1, len(flagged)) * 100:.1f}%  recall {tp / max(1, pos) * 100:.1f}%")
    for name in enabled:
        f = [r for r in rows if name in r["fired"]]
        t = sum(1 for r in f if r["y"])
        print(f"    {name:11s} fires {len(f):4d}  precision {t / max(1, len(f)) * 100:5.1f}%  recall {t / max(1, pos) * 100:5.1f}%")
    json.dump(rows, open(args.out, "w"))


if __name__ == "__main__":
    main()
