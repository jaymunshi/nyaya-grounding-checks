Copied verbatim from the project's dated research log (lines 394-404 of the ledger file, which is not released). Only the character encoding was repaired; no word was changed.
The date is the log's own entry. No external registry or version control fixes it; see README.md in this folder.

---

## Pre-registration: temporal labels test (logged 2026-10-15, before any run)
- 40 cases (`data/temporal/cases.json`, built by `build_cases.py`): renewal windows 8, deadlines 8, validity 6, age
  eligibility 6, scheduled events 6, staleness 6; 20 YES / 20 NO; today = 2026-10-15; answers computed by code.
- Arms: A no date · B "Today is 2026-10-15" in text · C date-tagged facts (now observed + key dates / day differences
  computed by code) · D C + deterministic check (verdict and days recomputed; failing field named, not the answer; ≤2
  retries; still failing = blocked, counted wrong).
- Models: Qwen3.5-0.8B/2B/4B/9B bf16, Qwen3.8-27B NF4; 3 runs at T=0.3; thinking off; scoring by code (VERDICT/DAYS lines).
- **Primary:** verdict accuracy, D − B per model, and the 0.8B vs 27B gap in each arm (cluster bootstrap over 40 cases).
  Secondary: exact days accuracy; per-kind accuracy; blocked rate. Report all arms whatever the result.
- Caveat to disclose: arm C hands the model the computed day differences, so C/D test whether a model reports
  code-computed temporal facts faithfully, not whether it can do date arithmetic.


(The ledger's next bullet, dated the same day, is an unrelated note on a quotation and is omitted.)
