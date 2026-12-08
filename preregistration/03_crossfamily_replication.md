Copied verbatim from the project's dated research log (lines 452-479 of the ledger file, which is not released). Only the character encoding was repaired; no word was changed.
The date is the log's own entry. No external registry or version control fixes it; see README.md in this folder.

---

## Pre-registration: cross-family replication (logged 2026-10-20, before any run; awaiting Jay's sign-off)
- Purpose: test whether the temporal (§2.1) and finance (§5.9) findings hold outside the Qwen family (reviewer
  objection "one model family"). Nothing else is rerun.
- Models (instruct versions; exact HF revision hashes recorded at download):
  - OLMo 2 (AI2, Apache-2.0, ungated): OLMo-2-0425-1B, OLMo-2-1124-7B, OLMo-2-1124-13B (bf16), OLMo-2-0325-32B (NF4).
  - Gemma 3 (Google, gated; only if Jay accepts the license on his HF account): gemma-3-1b/4b/12b (bf16), 27b (NF4).
  - Chosen before seeing any result, for a size ladder like the Qwen one. No model is added or dropped after results.
- Experiments unchanged: `pod/temporal_eval.py` (40 cases, arms A-D, seeds 0-2, T=0.3, top_p 0.95) and `pod/fin70v2.py`
  (70 questions, saved snapshot, arms A-D, seeds 0-2, same rules, same checks, same retries). Same judge for finance:
  Qwen3.8-27B NF4 label-token policy + grounding judge and HHEM, same prompts. Only code changes allowed: model
  loading / chat-template compatibility, logged in the code. No prompt changes per model.
- Primary outcomes (same as the Qwen runs): temporal verdict accuracy per arm, C−B and D−B with cluster-bootstrap CIs;
  finance any-violation per arm, B−A, D−C, unanswerable declined A→D, answerable correct A→D.
- Expectations written in advance (reported whatever happens): B < A in every model; D−C significant only in the
  smallest model(s); date-tagged ≥ date-in-text. A result against any of these is reported as found.
- Exclusion: only a model that cannot be loaded on the A40. Format-missing rates are reported, not used to exclude.
- If a family contradicts a claim in the abstract, the abstract is rewritten (scope the claim or state the exception).
- Hardware: RunPod A40 48 GB (same card as the paper's runs), same setup.sh. Budget cap for this round: US$25,
  stage timeouts + idle-GPU watchdog.
- AMENDMENT (2026-10-20, ~16:00 UTC, Jay's go; no output of any model in this round had been scored or read):
  add zai-org/GLM-4-32B-0414 (NF4) and mistralai/Mistral-Small-3.2-24B-Instruct-2506 (NF4), run after Gemma 3,
  before the judge pass. Reason: two more labs at the ~27B size where the headline claims sit. Model list now frozen.
- AMENDMENT 2 (same session, before any result): Mistral-Small-3.2-2506 ships no transformers tokenizer/chat template
  (mistral_common only) -> replaced by mistralai/Mistral-Small-3.1-24B-Instruct-2503. Its official chat template
  injects a default system message with the real current date (strftime_now) -> would contaminate arm A (no date)
  with 2026-10-20. Loader compat fix in common.py: plain v7 template, user turns only (as all other models), tokenizer
  fix_mistral_regex=True. Checked: OLMo 2, Gemma 3 and GLM-4 templates inject no date or system message.
  Side observation (not a result of this study): vendor templates may inject the date by default.
