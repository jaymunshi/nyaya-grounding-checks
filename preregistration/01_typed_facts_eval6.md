Copied verbatim from the project's dated research log (lines 267-275 of the ledger file, which is not released). Only the character encoding was repaired; no word was changed.
The date is the log's own entry. No external registry or version control fixes it; see README.md in this folder.

---

## Pre-registration: eval6, Nyāya at the input layer (logged 2026-10-15 ~00:40 UTC, before any eval6 output)
- All 150 unique RAGTruth Data2txt test prompts. Arms 2x2: raw / raw_rules / nyaya / nyaya_rules. nyaya = record
  rendered as PRATYAKṢA facts (yes/no attributes spelled out), ANUMĀNA values computed by code (review count, mean
  review stars, date range), ŚABDA reviews as attributed testimony, "anything not listed is unknown".
- Qwen3.8-27B NF4, greedy, thinking off, batch 8 for every arm (one batch mode), 300 tokens.
- Judges vs the ORIGINAL record: prompted 27B rule verifier (primary), HHEM-2.1, Nyāya record checks.
- **Primary:** nyaya_rules vs raw_rules, 27B-judge hallucination rate, paired bootstrap 95% CI over prompts.
  Secondary: nyaya vs raw (structure without rules). Report all arms whatever the sign.
- Caveat to disclose: judge is the same base model as the generator.
