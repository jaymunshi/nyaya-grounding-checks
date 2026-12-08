# Prompts

Every prompt used in the paper, in two forms. Nothing here is new: `source/` is copied unchanged from the scripts in
`experiments/`, and `rendered/` was produced by running those same copied functions on the released benchmarks. The rendered finance prompts
are withheld with the finance benchmark; the finance templates are in `source/pod__fin70v2.md`.

## Rendered prompts (exactly as the models received them)

| File | Contents |
|---|---|
| `rendered/temporal_prompts.jsonl` | 160 prompts: 40 cases × 4 arms. Arm D's first prompt is arm C's; its retry message is in `source/pod__temporal_eval.md` (`run`). |

The models' chat templates are applied on top (`apply_chat_template`, thinking off unless stated).

## Prompt templates (verbatim from the code)

| File | Used for | Paper |
|---|---|---|
| `source/pod__fin70v2.md` | Finance: rules prompt (arms B to D), fact-block rendering, arm D retry message and fixed "not available" answer, policy judge prompt, how the grounding judges are called | Sections 2.2, 3.1, Table 2 |
| `source/pod__temporal_eval.md` | Temporal: answer format, the four arms, the computed (anumāna) facts, arm D checks and retry message | Section 3.2, Table 3 |
| `source/pod__nyaya_prompt.md` | Grounding verifier prompt (record version) | Tables 4 to 6, finance grounding judge |
| `source/pod__verify600.md` | Verifier prompt for source texts, and the generic control prompt | Table 6, Section 3.4 |
| `source/pod__verify27b.md` | The 27B verifier (same prompt, 27B model) | Table 6, finance grounding judge |
| `source/pod__kev600.md` | Instruction given to the pointer-head checker | Table 6 |
| `source/pod__common.md` | System prompt and chat prefix for RAGTruth generation and the probe | Section 3.5, Supplementary |
| `source/pod__eval4.md` | Self-tagging note and generation prompt (reasoning policies) | Supplementary |
| `source/pod__eval5.md` | The check-in note inserted into the model's reasoning (fusion policy) | Supplementary |
| `source/pod__eval6.md` | Typed-facts test: rules and Nyāya-rendered context | Supplementary |
| `source/ragtruth_2026-09__nyaya_prompt.md` | September 2026 verifier prompt | Table 4 |
| `source/ragtruth_2026-09__nyaya_tagged.md` | September 2026 pramāṇa tagging prompt | Table 4 |

The AI labeling of unanswerable answers used the written rubric, `labels/RUBRIC_unanswerable.md`.

Generated from the scripts in `experiments/` and the files in `benchmarks/`; no prompt text was written by hand.
