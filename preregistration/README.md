# Pre-specified analyses

Three analyses were specified in writing before their runs, as dated entries in the project's research log. The
entries are copied here verbatim:

| File | Test | Logged |
|---|---|---|
| `01_typed_facts_eval6.md` | Typed facts at the input layer (RAGTruth data-to-text, 150 prompts) | 2026-10-15, about 00:40 UTC |
| `02_temporal_test.md` | Temporal labels test (40 cases, five Qwen models) | 2026-10-15 |
| `03_crossfamily_replication.md` | Cross-family replication (ten models), with two amendments | 2026-10-20 |

## What fixes the dates

Nothing external. The log was not under version control and was not deposited with a registry. The evidence of order
is internal, and is listed here so readers can weigh it:

- **Order within the log.** The log is append-only and its entries carry UTC times. The temporal entry sits after
  "Pod closed 2026-10-15 ~12:20 UTC" and before the temporal results entry (13:19 UTC). The typed-facts entry
  (about 00:40 UTC) precedes the typed-facts results entry (08:51 UTC).
- **Run logs.** The temporal run's stage log (pod clock, UTC) starts at 12:47:49. The replication run's stage log
  starts at 15:27:30 on 2026-10-20.
- **File times.** Local copies of the outputs carry download times: Qwen temporal outputs 2026-10-15 13:20 UTC; first
  replication output 2026-10-20 15:30 UTC.

## The replication amendments

Amendment 1 (about 16:00 UTC on 2026-10-20) added GLM-4-32B and a Mistral Small model. By then, temporal and finance
generation had finished for OLMo 2 1B and 7B (stage log 15:31 to 15:58 UTC). None of those outputs had been scored or
read, which the amendment states. Amendment 2, in the same session, replaced Mistral-Small-3.2 (no transformers
tokenizer) with Mistral-Small-3.1. It also used a plain chat template, because the official one injects the real
current date into the no-date arm.

## One deviation

The temporal entry says a still-failing answer in arm D is "blocked, counted wrong". The first scoring counted
blocked answers by their verdict. The paper and `analysis/temporal_blocked.py` now use the registered rule.
