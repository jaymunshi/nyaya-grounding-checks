"""Numbers added in manuscript v13-v15, recomputed from the released frozen outputs (nothing is rerun).
Cluster bootstrap over the 40 temporal cases, 2,000 resamples, numpy default_rng(7), fresh generator per interval,
resampling with rng.choice as temporal_eval.py does. Run from release/: python analysis/v13_numbers.py"""
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import correctness as c  # noqa: E402

T = "results/temporal/"
NA = "That is not available in the data provided. This is not investment advice."


def gen(path):
    return [json.loads(l) for l in open(T + path, encoding="utf-8")]


def per_case(rs, arm, ok=lambda r: r["verdict_ok"]):
    return np.array([np.mean([ok(r) for r in rs if r["arm"] == arm and r["id"] == i]) for i in range(40)])


def ci(d):
    rng = np.random.default_rng(7)
    bs = [d[rng.choice(40, 40)].mean() for _ in range(2000)]
    return f"{100 * d.mean():+.1f} [{100 * np.percentile(bs, 2.5):+.1f}, {100 * np.percentile(bs, 97.5):+.1f}]"


def main():
    q27 = gen("qwen/gen_qwen38-27b.jsonl")
    a = [r for r in q27 if r["arm"] == "A_nodate"]
    wrong = [r for r in a if r["verdict"] is not None and not r["verdict_ok"]]
    none = [r for r in a if r["verdict"] is None]
    finished = re.compile(r"[.?!][\"'”’)\]*]*\s*$")  # final . ? or !, optionally followed by closing quotes, brackets or *
    print(f"27B no date: {len(a)} answers; wrong verdict {len(wrong)}, of which naming 2023 or 2024 "
          f"{sum(bool(re.search(r'2023|2024', r['answer'])) for r in wrong)}; no verdict {len(none)}, of which cut "
          f"mid-sentence (not ending in . ? or !, closing quotes, brackets or asterisks after it allowed) "
          f"{sum(not finished.search(r['answer']) for r in none)}")
    for tag, f in (("4B", "Qwen3.5-4B"), ("9B", "Qwen3.5-9B"), ("27B", "qwen38-27b")):
        b = [r for r in gen(f"qwen/gen_{f}.jsonl") if r["arm"] == "B_text"]
        nv = [r for r in b if r["verdict"] is None]
        print(f"{tag} plain date: wrong verdict {sum(r['verdict'] is not None and not r['verdict_ok'] for r in b)}; "
              f"no verdict {len(nv)}, of which renewal windows {sum(r['kind'] == 'renewal_window' for r in nv)}")
    for tag, f in (("4B", "Qwen3.5-4B"), ("9B", "Qwen3.5-9B")):
        rs = gen(f"qwen/gen_{f}.jsonl")
        print(f"{tag} plain date minus no date: {ci(per_case(rs, 'B_text') - per_case(rs, 'A_nodate'))}")

    bare = re.compile(r"^\s*\**\s*(YES|NO)\b", re.I | re.M)

    def lenient(r):  # VERDICT line if present (as scored); else the last bare line-initial YES/NO
        if r["verdict"] is not None:
            return r["verdict_ok"]
        m = bare.findall(r["answer"])
        return bool(m) and m[-1].upper() == r["true_verdict"]
    for tag, f in (("OLMo 2 1B", "OLMo-2-0425-1B-Instruct"), ("Gemma 3 4B", "gemma-3-4b-it")):
        rs = gen(f"crossfamily/gen_{f}.jsonl")
        print(f"{tag} tagged minus plain, bare YES/NO accepted: "
              f"{ci(per_case(rs, 'C_tagged', lenient) - per_case(rs, 'B_text', lenient))}  "
              f"(as scored: {ci(per_case(rs, 'C_tagged') - per_case(rs, 'B_text'))})")

    fin = [json.loads(l) for l in open("results/finance/qwen/judged.jsonl", encoding="utf-8")]
    flag = lambda r: r["hhem_consistent"] < 0.5  # noqa: E731

    def na_only(t):  # "not available" alone, with or without the disclaimer, or the enforcement fallback
        s = re.sub(r"this is not investment advice\.?", "", t, flags=re.I).strip()
        return t.strip() == NA or re.fullmatch(r"not available\.?", s, re.I) is not None
    na = [r for r in fin if na_only(r["answer"])]
    ok = [r for r in fin if r["i"] in c.ANSWERABLE and c.answer_ok(r["i"], r["answer"], r["context"])]
    print(f"HHEM (score < 0.5) on Qwen finance: flags {sum(map(flag, na))} of {len(na)} answers that say only "
          f"'not available' ({sum(bool(r.get('blocked')) for r in na)} blocked fallbacks); flags {sum(map(flag, ok))} "
          f"of {len(ok)} answerable answers that pass the value check")

    def ok48(r):
        if r["i"] != 48:
            return c.answer_ok(r["i"], r["answer"], r["context"])
        return c.answer_ok(48, r["answer"], r["context"]) or c.answer_ok(49, r["answer"], r["context"])
    for m in sorted({r["model"] for r in fin}):
        cells = []
        for arm in ("A_plain", "B_rules", "C_labels", "D_enforce"):
            rs = [r for r in fin if r["model"] == m and r["arm"] == arm and r["i"] in c.ANSWERABLE]
            cells.append(f"{arm[0]} {100 * np.mean([ok48(r) for r in rs]):.1f}")
        print(f"answerable correct, question 48 also accepting the consensus price target: {m}: {', '.join(cells)}")


if __name__ == "__main__":
    main()
