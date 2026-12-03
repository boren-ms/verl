---
name: enus-dtest-eval
description: Evaluate the in-house EN-US dtest TER/EER suites, rescore saved ASR outputs, or report baseline comparisons using each metric's own five-dataset suite. Supports Display/Verb prompts and context ablations; use for EN-US dtest evaluation and reporting rather than OpenASR or training.
---

# EN-US dtest evaluation and baseline report

Produce reproducible standalone evaluation and baseline comparisons. TER and
EER have **different official five-dataset suites**. Decode their seven-dataset
union once per setting; report the two official suites separately.

Creating or editing this skill does not launch evaluations or schedules. For a
report-only request, use saved outputs. For rescoring, reuse immutable outputs
without decoding. For a requested evaluation, launch only missing datasets.

## Resolve the comparison

- Record the exact baseline checkpoint URI/revision and each target checkpoint,
  effective config, code/scorer revision, prompt style, context source/history,
  chain size, decoding parameters and limits. Preserve user-selected settings.
- In the established Step40/Final2082 comparison, baseline means **Step40 v2
  `2611s3a 40_merged`, without context**, and Ctx RL means Final2082. Do not
  substitute Step20, external reference scores, or the RL model's no-context
  result for that baseline. For a different task use its specified baseline;
  resolve ambiguity from existing state before asking for missing identity.
- Include Ctx RL with and without context when requested. Context-on for the
  established recipe uses generated text and full chains (`chain_size=-1`).
  H0 means context disabled, not `ContextPrompt(max_history=0)`.
- Read [suite and scoring contract](references/suites-and-scoring.md) before
  composing configs, replaying metrics, or forming any average.

## Evaluate or rescore

Read [execution and verification](references/evaluation.md) for the production
config, missing-only reuse and completion checks. For managed Brix/Ray
execution, read the repository's `.github/skills/run-asr-exp/SKILL.md` and its
`references/monitor-recover.md`; that skill owns resource lifecycle, monitoring
and scoped recovery. Resolve the repository from the active workspace, not a
historical experiment directory. Its standalone evaluation boundary applies:
this skill does not request training or OpenASR evaluation.

Before decoding, compose and save effective settings, verify loader/scorer,
all requested manifests and exact prompt budgets. Reuse completed data only
after matching model, task, references, original boundaries and saved context.
Preserve original hypotheses/contexts. Accept completion with exact native Ray
`SUCCEEDED`, full output audits and durable SHA256 readback. Explicitly record
user-accepted evidence gaps instead of inventing terminal proof.

For scoring replay, pass raw saved segment outputs through the production
scorer exactly once and compare per-parent counts against native fixed scores.
Do not double-parse hypotheses or reuse pre-fix cached TER.

## Compare with baseline and deliver

Read [report contract and helper schema](references/reporting.md). Generate
**separate compact TER and EER table figures**, using each suite's own members.
Each table contains baseline, target values, relative reductions versus that
baseline and its five-dataset **equal mean**. Keep full precision in evidence;
display two decimals. Optional count-weighted rates and union-seven TER are
separate, explicitly labeled supplementary results.

Use the openasr-report focused comparison layout: **experiments/settings as
rows**, five datasets as columns, then Average TER/EER and TER/EER RR versus
baseline. Use light-blue headers, a green average column, and green/red RR
text for improvement/regression. Keep per-dataset reductions in raw evidence;
the compact figure shows one suite-level RR column.

The bundled `scripts/compare.py` builds these two table figures, a workbook,
CSV tables and raw comparison/source-hash evidence from finalized summaries
and audits. It performs no remote operations and does not replace native or
reference audits. Use a fresh derived output directory.

For the full report, read the repository's
`.github/skills/report-experiment/SKILL.md`. Supply the verified tables,
baseline identities, resolved configuration differences, source hashes and
reused-output provenance. Produce compact PDF, `config_diff.json`, workbook
and evidence; standalone evaluation has Reward-core `N/A`. Follow its existing
note/homepage handoff unless opted out. Do not route EN-US suite tables through
an OpenASR dataset catalog or launch extra evaluations for a report.

Embed the TER and EER PNGs inline, link PDF/workbook, and state dataset-level
tradeoffs and evidence limits. Display-versus-Verb comparisons use matched
model/context pairs and one figure per metric/style (four when both styles
are requested). Compare context-on against both baseline and context-off when
requested; keep baseline reductions and incremental context gains distinct.
