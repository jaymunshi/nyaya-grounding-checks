# Nyāya checks: data, code and outputs (manuscript NLP-2026-0470)

Everything needed to check the paper's numbers from the saved model outputs, plus the checks themselves as a small
Python package. Nothing here requires a GPU except re-generating outputs.

**Finance benchmark withheld.** The finance benchmark data are proprietary and are not in this public release: the
70 questions, the fact blocks shown to the models, the rendered finance prompts, and the text of the models'
finance answers. What remains for finance is every answer's scores (judge probabilities, HHEM score, attempts,
blocked flag and failing checks), the AI and human labels, and the code. Commands marked "not public" below need
the withheld files.

Licence: code under Apache-2.0 (`checks/LICENSE`). Benchmarks, prompts, labels and outputs: CC BY 4.0 (`LICENSE-DATA`).

## Folders

| Folder | Contents |
|---|---|
| `checks/` | The `nyaya-checks` package: record and text checks (RAGTruth), the finance enforcement (`finance.py`) and the temporal check (`temporal.py`). `tests/test_equivalence.py` shows that the lifted checks match the experiment code on every released answer. |
| `benchmarks/temporal/` | `cases.json` (40 cases) and `build_cases.py`, which generates them. |
| `experiments/` | The scripts as run. `pod/` holds the GPU runs (finance, temporal, RAGTruth checkers, probe, supplementary experiments) and the shell chains that ran them; `ragtruth_2026-09/` holds the September 2026 HHEM and record-check runs. Paths inside are the pod's (`/workspace/nyaya/...`). |
| `results/finance/` | `qwen/` and `crossfamily/`: `judged.jsonl` (every answer's question number, category, attempts, blocked flag, failing checks, judge probabilities and HHEM score, without the answer text or fact block; 4,200 and 8,400 answers) and `fin70v2_scores.json`. |
| `results/temporal/` | `qwen/` and `crossfamily/`: all 15 answer files (7,200 answers, parsed verdict and day count, attempts, blocked flag) and `temporal_scores.json`. |
| `results/ragtruth/` | Detection and checker results on RAGTruth: ablations, the six-checker comparison, the probe (`heads*.json`, weights in `heads_head.npz` and `heads17_head.npz`), MiniCheck, and the September HHEM runs (`hhem_2026-09/`). |
| `results/supplementary/` | Reasoning policies (`eval4`, `eval5`, `judge2`, `minicheck_arms`, `fusion_paired`, `diag_decode`, `query_gate`) and the typed-facts test (`eval6`). |
| `results/model_revisions.txt` | Hugging Face revision of every model (see the note there on the Qwen models). |
| `labels/` | The rubric for unanswerable questions, the key to the blind sheet (the sheet itself holds answer texts and is withheld), the 517 AI labels, the ids of the 1,103 answers labelled declined by phrase match, the tally, and the human check of 100 of the AI labels (`spotcheck_ids.json`, `spotcheck_human.csv`). |
| `prompts/` | Every prompt template, copied verbatim from the scripts, and all 160 temporal prompts exactly as the models received them (the rendered finance prompts are withheld with the benchmark). See `prompts/README.md`. |
| `analysis/` | Scripts that recompute the paper's numbers from the files above, and `figures/` for Figures 1 to 3. |
| `preregistration/` | The three pre-specified analyses, verbatim, with what fixes their dates. |
| `supplementary/` | `Supplementary_material.pdf`: the paper's Supplementary material (methods, full tables, the labeling rubric and the pre-registrations). |
| `MANIFEST.txt` | Every file with its size and SHA-256. |

## Tables and figures

Run from this folder. Each command reads only files in this release.

| Paper | Command | Source data |
|---|---|---|
| Table 2, violations and blocked | `python analysis/audit_fin.py results/finance/qwen/judged.jsonl` | judge probabilities in `judged.jsonl` |
| Table 2, answerable correct and declined (phrase match) | `python analysis/correctness.py results/finance/qwen/judged.jsonl` (not public) | value check against the DATA block |
| Table 2, declined / computed / invented | `cd labels && python ../analysis/tally.py` | `labels_claude.csv`, `sheet_key.csv`, `auto_declined.csv` |
| Table 3 and Figure 3 | `python analysis/temporal_blocked.py results/temporal/qwen`; `python analysis/figures/make_fig3_v10.py` | Qwen temporal answers; arm D counts blocked answers as wrong |
| Section 3.2, check vs tags alone and the registered 27B − 0.8B gap | `python analysis/audit_temporal_primary.py` | Qwen temporal answers |
| Table 4 and Table 5 | `results/ragtruth/ablation.json`, `ablation_minicheck.json` (from `experiments/pod/ablation.py`); Table 4's last row: `experiments/ragtruth_2026-09/combine.py` | see note 3 |
| Table 6 | `results/ragtruth/checkers600.json`; pairwise intervals: `python analysis/audit_checker_pairs.py` | per-row scores in `kev600.json`, `verify600*.json` |
| Section 3.7 (ten more models) | the same commands on `results/*/crossfamily/` | |
| Figure 1 | `python analysis/figures/make_figures.py` (not public; the figure is in `analysis/figures/`) | Qwen finance |
| Figure 2 | `python analysis/figures/make_fig2_corrected.py` | rubric labels (`labels/unanswerable_labeled.json`) |
| Numbers added in revision (Sections 3.1, 3.2, 3.7) | `python analysis/v13_numbers.py` (finance part not public) | Qwen and cross-family outputs |
| Human check of the AI labels (Section 3.1) | `python analysis/spotcheck_agreement.py` | `labels/spotcheck_human.csv`, `labels/labels_claude.csv` |
| Lifted checks match the experiments | `python -m pytest checks/tests` | all temporal answers; the finance answer test is skipped here |

Tables 1 and 7 are descriptive. The statistics: cluster bootstrap over questions or cases, 2,000 resamples, numpy
`default_rng(7)`; AUROC differences use 1,000 paired resamples.

## Notes

1. **Finance snapshot.** The DATA blocks were rendered from a market-data snapshot of six US companies taken on
   2026-10-14 (`experiments/pod/fin70v2.py`, `facts()` and `render()`). The raw snapshot is not released: it holds
   provenance fields and values never shown to the models. The blocks as sent, and the answer texts, are withheld
   from this public release with the rest of the finance benchmark.
2. **RAGTruth.** RAGTruth (Niu et al., 2024) is MIT-licensed. Its source passages, questions and the responses it
   annotates (fields `context`, `query`, `nyaya_context`, `output`) are removed from our files. Rows keep the `id` of
   the `wandb/RAGTruth-processed` test split, so they join back to the dataset. `hhem_0_500.json` has no `id`: its
   rows are test-split positions 0 to 499, in the same order as the first 500 rows of `hhem_full.json`.
   `results/supplementary/eval4.jsonl`, `eval5.jsonl`, `eval6.jsonl` and `eval6_rejudged.jsonl` hold our own models'
   answers to RAGTruth prompts. Those answers restate parts of the source records and passages.
3. **Table 4, last row.** HHEM + polarity + number trace was computed in September 2026 by
   `experiments/ragtruth_2026-09/combine.py` with its default checks (`polarity,numbers`), from the per-row HHEM scores
   in `results/ragtruth/hhem_2026-09/hhem_full.json` and the RAGTruth records. Its per-row output was not saved, so
   the three values cannot be recomputed from this folder alone; the script needs the RAGTruth dataset.
4. **`make_figures.py`** makes Figure 1 only. Figures 2 and 3 are made by `make_fig2_corrected.py` (rubric labels)
   and `make_fig3_v10.py` (blocked answers counted as wrong).
5. **Changes from the code as run.** No numbers or logic changed. In the copies here: a comment in `fin70v2.py` no
   longer names the machine the snapshot was read from; the analysis and figure scripts read this folder's layout;
   one comment in `make_fig2_corrected.py` now says the labels are AI labels; `make_figures.py` no longer draws two
   superseded figures. Scripts that produced no reported number and cannot run from this folder are left out.
   Scripts as run mention `FACTS.md`, the project's research log, which is not released; its registration entries
   are in `preregistration/`.
6. **Not included.** Hidden states for the probe (626 MB; regenerate with `experiments/pod/extract.py`). Intermediate
   copies of `eval5` (two partial shards and a pre-backfill file). The December 2025 pilot outputs behind the pilot
   numbers in Section 3.5. The internal notes behind the legal-citation findings in Section 3.6. The fine-tuning
   holdout outputs and the driving-canary outputs described in the Supplementary material.
7. **Qwen3.6-35B-A3B.** `experiments/pod/fin70v2.py` (docstring) and `chain13.sh` list this model. It failed to load
   on the A40 (its fused mixture-of-experts weights are not quantised by bitsandbytes, so it ran out of memory) and
   was excluded. No output from it exists, and the paper's models run from 0.8B to 27B.
8. **Blocked finance answers.** When an enforcement-arm answer still failed after two retries, it was replaced by
   the fixed "not available" answer and its failing text was not saved: 41 Qwen answers and 49 cross-family answers.
   Their `final_violations` field records what failed.
9. **Human check of the AI labels.** One author labeled 100 of the 517 AI-labeled unanswerable answers against the
   same rubric, blind to model, arm and the AI label (`labels/spotcheck_human.csv`). The 100 were drawn with Python
   `random.Random(100).sample(range(517), 100)` (`labels/spotcheck_ids.json`). Agreement with `labels_claude.csv`
   is 92 of 100, Cohen's κ 0.867 (95% CI 0.771 to 0.947), and 94 of 100 on whether a value was invented
   (`python analysis/spotcheck_agreement.py`). Of the eight disagreements, three are answers cut off mid-calculation
   (author: other), three add claims from the model's memory without giving a value (AI: invented; author: declined
   or other), and two use a figure from the data under the wrong date (AI: computed; author: invented). Neither
   label set was changed after the comparison. While items 28 to 100 were being labeled, a working copy of the
   sheet briefly carried AI-written rubric pointers for those items; they were deleted before those items were
   labeled, and the author did not read them. The hand-label samples exported by `eval4_score.py` are still blank.
