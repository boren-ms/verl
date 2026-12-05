---
name: inhouse-tiers-eval
description: Evaluate the multilingual inhouse dtest TER/EER suites for one Tier, a selected subset, or all four Tiers; monitor or recover that scope and report verified saved results as locale-average RER tables, Excel and PDF. Use enus-dtest-eval for the separate EN-US five-dataset suites.
---

# Inhouse Tier TER/EER evaluation and report

Support `Tier1` through `Tier4` independently or together. Accept `T1`, `tier2`,
`Tier 3`, comma-separated selections, and `all`/`full`. When a new evaluation
request omits Tier selection, use all four and state that scope. A continuation
inherits its existing selection; a report uses its selected saved scope.
Do not interpret `T2-1` as a Tier or add unrequested Tiers to a subset request.

Creating this skill does not execute evaluation, schedule monitoring or change
existing resources. Select the operating mode from the user's request:

- **Evaluate:** resolve checkpoint and recipe, prepare/audit selected data,
  decode each Tier's TER/EER union once, verify, CPU replay, report and pause.
- **Report:** use saved CPU-verified results; no decoding or scoring to fill gaps.
- **Status:** inspect only; do not launch, recover, pause or install a timer.
- **Rescore:** only when requested, reuse saved hypotheses through the production
  scorer; preserve prior summaries and distinguish this new scoring lineage.

## Establish scope and evidence

Resolve the active verl checkout. Shared helpers live at
`plugins/phimm/scripts/inhouse_dtest_tiers/` relative to that checkout. Read
[suite contract](references/suite-contract.md) before generating configurations
or averaging. Resolve an exact target model URI/revision and the intended
reference; the catalog's historical model does not select a new target for the
user. Reuse an unambiguous checkpoint from the current request/state; otherwise
ask for the missing identity while completing local planning.

Use the bundled local planner to pin and inspect the selection. It performs no
remote operations and does not create launch authorization:

```bash
uv run --no-project --python /path/to/verl/.venv/bin/python \
  /path/to/skill/scripts/plan_scope.py \
  --catalog /path/to/verl/plugins/phimm/scripts/inhouse_dtest_tiers/catalog.json \
  --tiers T2 T4 --mode evaluate --model /exact/checkpoint/or/blob/URI \
  --output /new/run-root/planning
```

Use `--tiers all` for all four. `--mode report` or `status` does not require
`--model`; it records the catalog model only as historical metadata. The output
contains `plan.json`, `catalog.selected.json`, `groups.json` and default
`presentation_preferences.json`. All output directories must be new. Source
catalog and input file hashes remain pinned. Use existing explicit presentation
preferences instead of overwriting them on a report refresh.

The planner does not compose Hydra or repoint historical helpers. Treat its
selected catalog as the scope contract; bind it deliberately when implementing
the run's preparation, preflight, comparison and collection stages. Historical
`request.json`, generated presets and `tmp/` runners contain old identities and
must not be launched unchanged for a new job. If required implementation files
are absent from a checkout, report the exact missing dependencies rather than
claiming a runnable evaluation or fetching arbitrary substitutes.

## Execute selected Tiers

For evaluation or authorized recovery, read
[execution and recovery](references/execution.md), then the active repository's
`.github/skills/run-asr-exp/SKILL.md` and `references/monitor-recover.md` for
Brix/Ray lifecycle and the current-chat monitor. This is standalone inhouse
evaluation: its requested suites and locale TER/EER figures replace generic
OpenASR/OpenLong display defaults; no training or extra suite is implied.

Each selected Tier becomes ready independently. Never wait for another Tier's
preparation or evaluation once that Tier passes its full audits and production
preflight. Preserve exact model, data, references, prompt, scorer versions,
priority and topology across continuation. Diagnosis precedes retry; successful
decode/CPU stages and consumed resume receipts are never replayed implicitly.

## Compare and deliver

Read [reporting](references/reporting.md). Produce a full canonical dataset and
locale workbook plus separate TER/EER panels for each selected Tier. Default
inline tables contain every locale average and a final **Average**, with
`Reference` as baseline, `Repro` as target and only **Repro RER (%)** displayed.
No outlier threshold or T2 subdivisions are applied unless requested. The final
Average is the arithmetic mean of unrounded locale RERs; it is distinct from
each locale's equal-dataset mean. Missing coverage remains Pending.

Use verified saved corrections only when explicitly selected and provenance
matches; preserve the original comparison and rerun lineage. A past zh-TW
correction is not a default override for a new model/run. Report writing never
authorizes a new evaluation or rescore.

Use `report-experiment` for PDF/evidence and `obsidian-research-notes` for the
existing detailed note and daily homepage unless opted out. Use this skill's
inhouse tables instead of OpenASR WER tables; absent training/reward histories
are N/A. Numerically verify workbook cells, visually inspect all table figures
and rendered PDF pages, embed selected-Tier figures in Chat, and link PDF,
workbooks and note. Preserve unrelated vault content and state whether edits
are local or published. Commit/push only when requested.

Track observed scores, verified reports and visible delivery separately. Close
an execution monitor only after all selected requested results, final delivery
and exact resource pause checks succeed (or an explicit keep-running exception
is recorded). Disable only that monitor and remove only its unique cron marker.
