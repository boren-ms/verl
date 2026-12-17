# Evaluation overview on status updates

For ASR experiment monitoring, lead each delivered update with a compact table
figure comparing the identified experiments and baseline, then show the validation
trajectory figures. Honor an explicit different presentation or figure opt-out.
This requirement formats existing evidence; editing the skill does not launch
jobs, create timers, rerun evaluation or change evaluation scope.

## Columns and rows

Use this default column order for OpenASR/OpenLong monitoring:

| Experiment | Short description | LF avg WER (%) ↓ | Current training step / target | EN-LB7 avg WER (%) ↓ | ML-LB avg WER (%) ↓ | OpenEN avg, legacy 9 sets (%) ↓ | OpenML avg, legacy (%) ↓ | ES_MLS WER (%) ↓ |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: |

The LF, EN-LB7 and ML-LB columns are the headline (the three main tables of
openasr-report, in open_asr_leaderboard terms). The two legacy columns stay next
to them for continuity with earlier reports; do not drop them.

Each identified experiment/checkpoint is one row. Preserve the user's experiment
order and baseline choice; include only requested or already tracked runs.
Use concise labels and one or two lines describing the material configuration
change. Do not copy a previous experiment's names, reward settings or scores into
new comparisons. Adapt suite columns when the user explicitly selects other
metrics or suites; TER, EER and CER must retain their own units and definitions.

The training column shows the latest verified completed absolute optimizer step
and persisted target. It is independent of the metric checkpoint. Unknown progress
is `Pending / target`; initialization is not evidence of step zero. For an external
pretrained reference without an RL target, use `N/A`. Evaluation's local step zero
never replaces the producer checkpoint step. Retain measured historical results
for stopped runs and label their status.

## Metric aggregation and source selection

Resolve exact dataset identities and groups using the canonical definitions in
[openasr-report](../../openasr-report/SKILL.md), including its builder's
`canonical_mapping`, `LF_DATASETS`, `CORAAL_SUBSETS`, `OPENASR_DATASETS`,
`OPENASR_AVG_DATASETS`, `OPENASR_ML_GROUPS` and `OPENML_LB_GROUPS`. Never alias cleaned and uncleaned datasets by resemblance.
Aggregate unrounded WER fractions first, multiply by 100 for display and normally
show three decimals. Do not compute an overall mean across these suite columns.

- **LF (OpenLong):** equal mean of Earnings21, Earnings22 and the CORAAL macro
  WER (mean of the eight subset WERs ATL/DCA/DCB/DTA/LES/PRV/ROC/VLD), as in the
  open_asr_leaderboard long-form table. Validation logs it as
  `val-core/openlong/p_err` (same value as `macro_p_err`); CORAAL is
  `val-core/coraal/p_err`. Runs before 2026-12-17 logged the pooled CORAAL as
  `val-core/coraal/p_err`: for them read `val-core/coraal/macro_p_err` and
  `val-core/openlong/macro_p_err`, and never use the old pooled value as CORAAL.
  A missing subset means no CORAAL/LF value (`Pending`), never the pooled one. Until the final
  evaluation is ready, use the latest complete audited validation cohort with all
  three datasets at the same producer step. If a newer cohort is partial, retain
  the last complete cohort and identify its step. Otherwise show `Pending`.
  Replace it with final evaluation scores only after the exact final evaluation
  succeeds and its requested coverage and producer checkpoint pass audit.
- **OpenEN (EN-LB7):** mean of the seven open_asr_leaderboard public English
  sets (`OPENASR_AVG_DATASETS`); LibriSpeech clean/other are not averaged.
  Label the VoxPopuli version (full 628 rows vs old presegmented 631). Show `Pending`
  until the audited final evaluation is complete; do not infer it from a few
  training-validation datasets.
- **OpenEN, legacy 9 sets:** mean of the seven EN-LB7 sets plus LibriSpeech
  clean/other (the previous headline). Same `Pending` rule.
- **OpenML (legacy):** equal mean of seven language means over the 17 canonical datasets.
  Compute each language mean first; do not average all 17 datasets directly.
  Keep `Pending` until the audited final evaluation is complete. This is the
  legacy `p_err` metric.
- **OpenML-LB:** leaderboard metric (`lb_p_err`, scorer `val_openasr_ml_lb`):
  mean of per-language means over the 11 open_asr_leaderboard multilingual
  languages de/es/fr/hi/hy/it/nl/pt/ur/vi/zh (zh CER; hi = `monsoon_hi_in` only,
  one dataset fewer than the leaderboard). With partial coverage average only
  languages with data and state the coverage (for example `10/11`). Keep
  `Pending` until complete.
- **ES_MLS:** latest complete audited native validation for that exact dataset,
  then replace with the audited final evaluation value. Its validation checkpoint
  can differ from the latest complete OpenLong cohort; retain both identities.

The default full evaluation has 36 datasets, including Chinese/Vietnamese OpenExt
and the LB-only Armenian/Urdu sets (`hy_fleurs`, `hy_mcv`, `ur_fleurs`).
OpenExt stays in that evaluation and its full report but is omitted from this
compact table. A narrower explicit evaluation scope stays narrower; unsupported
suite columns remain pending or follow the user's requested layout. Never launch
extra evaluations solely to fill the overview.

Accept completed metrics only with exact run/submission/checkpoint identity,
stable detail artifacts, coverage and native scoring evidence. Retain paths,
hashes, counts, context/decoding policy and audits. Final evaluation requires live
terminal success plus coverage audit, not a submission receipt or existing cell.
Missing values are `Pending`, never zero or values borrowed from the baseline.
Disclose differing source revisions, budgets, reward normalization, validation
cadence, context, decoding and reference normalization where material. Do not
present a historical comparison as an isolated ablation or a paired error-count
improvement without supporting evidence. If WERR is explicitly requested, follow
the canonical report's matched-coverage arithmetic and provenance rules; WERR is
always relative (`1 - B/A`), never a percentage-point delta.

## Figure and delivery

Use the established chat palette consistently across table rows and curve series.
When no palette exists, use orange for the reference and blue for the candidate.
Follow the example's light background (`#F5F7FB`), dark navy header (`#21324A`),
white cell dividers, dark readable text and lightly tinted experiment rows.
Bold experiment names, numeric scores and progress; give descriptions more width.
Wrap labels and increase row/figure size rather than shrinking text. Split long
tables with repeated headers when necessary.

Use a task-specific title such as `<Experiment> · evaluation overview`. Add a
short source-policy subtitle and a status line identifying phase and metric
checkpoint/source (`Validation`, `Final` or `Pending`). Keep concise aggregation
and comparison notes below the table; retain detailed provenance in JSON.
Show evidence freshness and generation time separately, using the user's timezone
for visible timestamps and UTC in machine-readable records. A fresh rendering
does not make unchanged source evidence new.

Save stable `overview.png`, `overview.pdf` and `overview.json` under the pipeline
report root, together with the reusable generator. JSON records the exact rendered
values, column/row order, units, suite membership and aggregation, per-metric
source type/checkpoint, source paths/hashes, coverage, run identities, verified
training progress, evidence times, generation time and caveats. Persist the policy
and output paths in monitor state and its execution prompt so later turns retain
the requirement. Reuse an existing renderer when it satisfies this contract.

Regenerate after collecting current evidence on every monitor pass, even when
scores remain pending or unchanged. Check values against the saved evidence and
inspect the image for clipping and legibility. Embed the overview PNG first in
the same-chat reply using its absolute path, followed by both the per-dataset and
macro WER figures. Record delivery separately from full-report cursors. If the
source or renderer fails, explain the concrete failure and label any retained
figure with its last verified evidence time; keep authorized health/recovery work
moving.

This status table does not trigger a workbook/PDF report refresh by itself or
replace the canonical full evaluation workbook/table and the
[OpenLong-focused report view](../../report-experiment/references/evaluation-comparison-table.md#openlong-focused-experiment-view).
