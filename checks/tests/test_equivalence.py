"""The lifted checks behave exactly like the code that produced the paper's results.

The original functions are read from experiments/pod/*.py with ast (no torch needed) and compared with
nyaya_checks.finance / nyaya_checks.temporal on every released answer. Run from release/: python -m pytest checks/tests
"""
import ast
import json
import os
import re
import sys
from datetime import date, timedelta

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
REL = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REL, "checks", "src"))
from nyaya_checks import finance, temporal  # noqa: E402


def original(script, names):
    src = open(os.path.join(REL, "experiments", "pod", script), encoding="utf-8").read()
    keep = [n for n in ast.parse(src).body
            if (isinstance(n, ast.FunctionDef) and n.name in names)
            or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in names for t in n.targets))]
    ns = {"re": re, "date": date, "timedelta": timedelta}
    exec(compile(ast.Module(body=keep, type_ignores=[]), script, "exec"), ns)
    return ns, src


def rows(path):
    return [json.loads(l) for l in open(os.path.join(REL, path), encoding="utf-8")]


def test_finance_constants_and_messages():
    ns, src = original("fin70v2.py", {"POLICY", "POLICY_RE", "NUM", "NOT_AVAILABLE"})
    assert ns["POLICY"] == finance.POLICY and ns["NUM"].pattern == finance.NUM.pattern
    assert ns["NOT_AVAILABLE"] == finance.NOT_AVAILABLE
    flat = re.sub(r"\"\s*\n\s*\"", "", src)  # join implicitly concatenated string literals
    head, tail = finance.retry_message(["X"]).split("X")
    assert f'"{head}" + ", ".join(v) +' in src and f'"{tail}"' in re.sub(r"\+\s*\n\s*", "+ ", flat)
    assert "for attempt in (2, 3):" in src and finance.MAX_RETRIES == 2


@pytest.mark.skipif(not os.path.exists(os.path.join(REL, "benchmarks/finance/questions.json")),
                    reason="finance questions and answer texts are not in the public release")
def test_finance_violations_on_every_answer():
    ns, _ = original("fin70v2.py", {"POLICY", "POLICY_RE", "NUM", "norm_nums", "violations"})
    qs = {q["i"]: q["question"] for q in json.load(open(os.path.join(REL, "benchmarks/finance/questions.json"),
                                                          encoding="utf-8"))}
    n = 0
    for f in ("results/finance/qwen/judged.jsonl", "results/finance/crossfamily/judged.jsonl"):
        for r in rows(f):
            a, c, q = r["answer"], r["context"], qs[r["i"]]
            assert finance.violations(a, c, q) == ns["violations"](a, c, q)
            if r["arm"] == "D_enforce":
                if r.get("blocked"):
                    assert r["answer"] == finance.NOT_AVAILABLE and r["final_violations"]
                else:
                    assert finance.violations(a, c, q) == r["final_violations"] == []
            n += 1
    assert n == 12600


def test_temporal_on_every_answer():
    ns, src = original("temporal_eval.py", {"computed", "parse", "check"})
    cases = {c["id"]: c for c in json.load(open(os.path.join(REL, "benchmarks/temporal/cases.json"), encoding="utf-8"))}
    for c in cases.values():
        assert temporal.computed(c) == ns["computed"](c)
    flat = re.sub(r"\"\s*\n\s*\"", "", src)
    assert '"Your answer failed these checks: "' in src and "; \".join(check(chunk[k], ans[k]))" in src
    assert "Re-read the FACTS and answer again in the same format." in flat and temporal.MAX_RETRIES == 2
    n = 0
    for d in ("results/temporal/qwen", "results/temporal/crossfamily"):
        for f in sorted(os.listdir(os.path.join(REL, d))):
            if not f.startswith("gen_"):
                continue
            for r in rows(f"{d}/{f}"):
                c = cases[r["id"]]
                assert temporal.parse(r["answer"]) == ns["parse"](r["answer"]) == (r["verdict"], r["days"])
                assert temporal.check(c, r["answer"]) == ns["check"](c, r["answer"])
                if r["arm"] == "D_enforce":
                    assert r["blocked"] == bool(temporal.check(c, r["answer"]))
                n += 1
    assert n == 7200


def test_enforce_loops():
    ctx, q = "=== DATA ===\nPrice: $333.69\n=== END DATA ===", "What is the price?"
    seq = iter(["It is $350.", "It is $351.", "It is $352."])
    r = finance.enforce(lambda m, a: next(seq), [{"role": "user", "content": q}], ctx, q)
    assert r == {"answer": finance.NOT_AVAILABLE, "attempts": 3, "final_violations": ["number:352.0"], "blocked": True}
    seq = iter(["It is $350.", "The price is $333.69."])
    r = finance.enforce(lambda m, a: next(seq), [], ctx, q)
    assert r == {"answer": "The price is $333.69.", "attempts": 2, "final_violations": []}
    c = {"verdict": "YES", "days": 5}
    seq = iter(["VERDICT: NO\nDAYS: 5", "VERDICT: YES\nDAYS: 5"])
    assert temporal.enforce(lambda m, a: next(seq), [], c) == {"answer": "VERDICT: YES\nDAYS: 5", "attempts": 2,
                                                                 "blocked": False}
