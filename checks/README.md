# nyaya-checks

Runtime checks that reject LLM output whose claims do not trace to the facts the model was shown.
Organised by the four pramāṇas (means of valid knowledge) of Nyāya epistemology:

| Pramāṇa | Check | Module |
|---|---|---|
| Pratyakṣa (perception) | identifiers must occur verbatim in the source | `record.check_vocabulary`, `text.unlocked_names` |
| Anumāna (inference) | every number must trace to the source | `record.check_numbers`, `text.untraced_numbers`, `finance.violations` |
| Upamāna (comparison) | values keep the polarity/unit of their source field | `record.check_polarity` |
| Śabda (testimony) | claims stay inside their own source | (domain-specific; see the paper, Section 2) |

Modules:

- `finance`: the enforcement used in the paper's finance benchmark (arm D). Number trace (integers below 10 exempt;
  display rounding of 0.051 or 0.6% allowed), five policy pattern classes, the retry message, at most two retries,
  and the fixed "not available" fallback.
- `temporal`: the check used in the paper's temporal test (arm D). Day differences computed by code, VERDICT/DAYS
  parsing, the check, the retry message (it names the failing field, which on a YES/NO question reveals that the
  verdict was wrong) and at most two retries; a still-failing answer is blocked.
- `record`, `text`: the record and text checks from the RAGTruth experiments.

`finance` and `temporal` are copied from the experiment scripts without change. `tests/test_equivalence.py` compares
them with the original functions on all 12,600 released finance answers and all 7,200 temporal answers. For
temporal, it also reproduces every recorded blocked flag. For finance, a blocked answer was replaced by the fallback
and its failing text was not saved, so the test can only confirm that every unblocked enforcement answer passes the
checks and that every blocked one holds the fallback with its recorded failures.

**Policy.** On failure, hand the failure list back to the model and regenerate. Never edit the output. After a
bounded number of retries, drop it.

**Where it helps.** On RAGTruth data-to-text, the polarity check adds +1.9 balanced accuracy [95% CI 0.4, 3.3] to
HHEM-2.1 (`results/ragtruth/ablation.json`). Text-only checks did not help on prose. Use record checks where the
source is structured. Details and failure cases: the paper (NLP-2026-0470).

Licence: Apache-2.0.
