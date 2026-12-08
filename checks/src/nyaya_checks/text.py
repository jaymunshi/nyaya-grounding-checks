"""Nyāya checks for text generated from a free-text source.

Measured on RAGTruth QA and summarisation (see the paper, Table 3): these are not significant on their own and fire
on ~20% of correct summaries, because summaries paraphrase. Use them where exact values and names matter and the
source states them verbatim; prefer the record checks when the source is structured.
"""
import re

SAFE = {"1", "2", "3", "4", "5", "one", "two", "three", "first", "second"}
NUM = re.compile(r"(?<![\w.])\d[\d,]*(?:\.\d+)?")
NAME = re.compile(r"\b([A-Z][a-z]+(?:\s+(?:of|de|van|von|al|bin|the)?\s*[A-Z][a-z]+)+)\b")


def _norm(n):
    n = n.replace(",", "")
    return n.rstrip("0").rstrip(".") if "." in n else n


def untraced_numbers(source, output):
    """Anumāna: numbers in the output that do not occur in the source."""
    have = {_norm(x) for x in NUM.findall(source)}
    return [x for x in NUM.findall(output) if _norm(x) not in have and _norm(x) not in SAFE]


def unlocked_names(source, output):
    """Pratyakṣa: multi-word proper names in the output that do not occur in the source."""
    s = source.lower()
    return [m for m in NAME.findall(output) if m.lower() not in s]
