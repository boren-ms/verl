---
name: openasr-report
description: Build or extend the canonical OpenASR Excel comparison workbook (EN-LB7, ML-LB and LF main tables in open_asr_leaderboard terms, legacy OpenML/OpenLong/OpenExt in an appendix) and its colored HTML table from completed evaluation metrics, metadata, and exact result paths. Use for baseline-aware WER/WERR reporting; do not use it to launch evaluations, analyze utterance-level errors, or update an Obsidian vault.
---

# OpenASR Comparison Report (xlsx)

Generate an Excel report (`.xlsx`) that compares a new model column against the `r2611v1` baseline (and any other model columns already present in a prior report). By default a report shows three main tables in open_asr_leaderboard terms (decided 2026-12-17):

- **EN-LB7**: the seven leaderboard public English sets and their simple mean. LibriSpeech clean/other are not reported (removed 2026-12-17, together with the legacy 9-set English mean).
- **ML-LB**: `lb_p_err` for the 11 leaderboard languages (zh/de/fr/it/es/pt/hi/nl/hy/ur/vi), grouped by language with language means, and the mean of the language means; zh is CER and hi is `monsoon_hi_in` only.
- **LF** (long-form): Earnings21, Earnings22 and CORAAL, where CORAAL is the **macro** WER (mean of the eight subset WERs ATL/DCA/DCB/DTA/LES/PRV/ROC/VLD, each pooled within its subset), and their simple mean. This matches the open_asr_leaderboard long-form table (`normalizer/eval_utils.py` `longform_averages`; datasets `hf-audio/asr-leaderboard-longform` and `bezzam/coraal`).

The other former definitions (legacy OpenML `p_err`, OpenExt, the former 8-language ML-LB and OpenLong with pooled CORAAL) stay in an appendix and are never dropped. The appendix is the former `openasr` sheet without its English block.

**LF segmentation note** (also written under the LF table): our LF input is Smart VAD segments of at most 30 s (`openlong_seg_verb_langhint_zip.yaml`), decoded separately, joined in `seg_start` order and scored against the full-recording reference. The leaderboard's audio LLMs instead cut fixed 30 s chunks from time 0. Data (44/125/271 recordings, references byte-identical to the HF datasets), normalizer (`EnglishTextNormalizer`), kaldialign scoring with compound merging, CORAAL macro and the three-set mean are the same.

This skill is report-only. It consumes completed evaluation evidence and writes
an `.xlsx`; it does not launch jobs or publish results to another repository.

## When to Use

- A verl ASR eval job (`eval_openasr` and/or `eval_openasr_ml`) has just produced per-dataset WERs and you need the canonical Excel report.
- Adding another checkpoint as a new column (B, C, D, ...) to an existing xlsx report.
- Reporting on a `global_step_<N>` checkpoint after training.

## Layout

Sheets, in order: `headline`, `EN-LB7`, `ML-LB`, `LF`, `appendix`, `model_info`, `dataset_results`.

`headline` rows: **`EN-LB7 avg`**, **`ML-LB avg`** and **`LF avg`** (bold, green), then a `Legacy (appendix)` section row followed by `OpenML avg (legacy)`, `ML-LB avg (old, 8 langs)` (de/es/fr/hy/it/nl/pt/vi, zh/hi/ur excluded), `OpenExt avg (legacy)` and `LF avg (legacy, pooled CORAAL)`. Each row has one value per model column, a matched-coverage WERR per non-baseline column, and a definition. The `ML-LB avg` definition states each model's language coverage (for example `seed 11/11; cand 9/11`) and the `LF avg` definition each model's dataset coverage (for example `cand 2/3 (CORAAL macro missing: no DCA)`). A missing input leaves a headline blank; legacy values are never used in its place. Lead reports, tables and chat summaries with the three headline rows and show the legacy rows below them.

Main tables (row 1 model labels, row 2 column letters and `A->B`, ... WERR headers; data from row 3; notes below each table):

- **`EN-LB7`**: `ami_clean`, `earnings22-cleaned-aa-chunked`, `gigaspeech_clean`, `monsoon_en_in`, `spgispeech_clean`, `voxpopuli-cleaned-aa`, `urgent2024`, then `avg (EN-LB7)`.
- **`ML-LB`**: for each of de, es, fr, hi, hy, it, nl, pt, ur, vi, zh the dataset rows (values `lb:<ds>`) and `<lang> avg` (yellow), then `avg (ML-LB, 11 langs)` (green; mean of the available language means) and `languages` (coverage `n/11`). Datasets: de `de_fleurs`, `de_mcv`; es `es_fleurs`, `es_mcv`, `es_mls`; fr `fr_fleurs`, `fr_mcv`, `fr_mls`; hi `monsoon_hi_in` (Monsoon OIWER; the leaderboard's hi has one more dataset that we do not evaluate); hy `hy_fleurs`, `hy_mcv`; it `it_fleurs`, `it_mcv`, `it_mls`; nl `nl_fleurs`, `nl_mcv`, `nl_mls`; pt `pt_fleurs`, `pt_mls`; ur `ur_fleurs`; vi `vi_fleurs`, `vi_mcv`; zh `zh_fleurs`, `zh_aishell1` (CER).
- **`LF`**: `earnings21`, `earnings22`, the eight subset rows `coraal_ATL` ... `coraal_VLD`, `coraal (macro)` (yellow), `avg (LF)` (green; mean of `earnings21`, `earnings22` and `coraal (macro)`) and `datasets` (coverage `n/3`, naming the missing subsets). `coraal (macro)` is only an explicitly supplied macro (logged `val-core/coraal/macro_p_err`, or `coraal_macro` in JSON), otherwise blank; it is never computed from the subset rows. It is **never** replaced by the pooled CORAAL WER; with a blank CORAAL, `avg (LF)` covers 2/3 and its WERR uses matched coverage. The notes state the macro rule and the Smart VAD segmentation difference above.

`appendix` (the former `openasr` sheet without its English block; older workbooks with an `openasr` sheet are still read, and their LibriSpeech values are dropped; an `appendix` sheet that still starts with the `OpenEN` block, written only by unmerged PR #22 revisions such as `93a68e5`, is rejected with an error: rebuild such a report from its original metrics):

- **Row 2** `Header`: `<baseline-label>`, `<model-label-1>`, ..., `WERR` (one per non-baseline column). **Row 3** `OpenML`: `A`, `B`, ..., `A->B`, ...
- **Rows 4–27** legacy `p_err` datasets of de/es/fr/hi/it/nl/pt with `<lang> avg` rows; **row 28** `avg` (mean of the seven language means).
- **Row 29** `OpenLong`; **rows 30–32** `earnings21`, `earnings22`, `coraal (pooled)` (labelled `coraal` in workbooks written before 2026-12-17 and read as pooled); **row 33** `avg (pooled CORAAL)`.
- **Row 34** `OpenExt`; **rows 35–40** `zh_fleurs`, `zh_aishell1`, `zh avg`, `vi_fleurs`, `vi_mcv`, `vi avg`; **row 41** `avg`. Chinese is CER, Vietnamese WER (legacy scorers).
- **Row 42** `OpenML-LB`; **rows 43–77** `<ds> (LB)` rows with `<lang> avg (LB)` for the 11 languages; **row 78** `avg (LB)`; **row 79** `languages (LB)`. The `ML-LB` main table shows the same values. Workbooks written with the former 8-language OpenML-LB layout are still accepted by `--extend-xlsx`.

The LB metric (`lb_p_err`, scorer `val_openasr_ml_lb`, open_asr_leaderboard@7696cace21 normalizer + compound merge; see `plugins/phimm/src/recipe/phimm/utils/open_asr_normalizer/upstream/README.md`) differs from legacy `p_err` mainly by merging compounds (usually lower WER) and by not modernizing Portuguese spelling (pt usually higher WER).

**WERR columns**: `1 - model / baseline` for every available pair with a positive baseline. Dataset rows use Excel formulas; mean rows store numeric matched-coverage WERR. Positive values mean improvement; negative values mean regression. Do not remove deltas because baseline checkpoint/scoring provenance is incomplete.

Formatting: data columns center-aligned; header rows light blue; language/group means (`<lang> avg`, `coraal (macro)`) light yellow; overall means light green; WERR columns carry a 3-color scale (red ← 0 → green) with midpoint 0; numeric cells `0.00%`. Keep the tables free of cell comments, coverage banners and footers beyond the fixed notes; put model information and result paths in the metadata sheets.

### CORAAL inputs

- Report keys: `coraal` is the **CORAAL macro** WER, `coraal_pooled` the corpus-pooled WER (appendix only), and `coraal_ATL`, `coraal_DCA`, `coraal_DCB`, `coraal_DTA`, `coraal_LES`, `coraal_PRV`, `coraal_ROC`, `coraal_VLD` (upper-case subset names) the subset WERs from `val-aux/coraal_<SUBSET>/p_err/mean@1`.
- Logs: `val-core/coraal/p_err` is the **pooled** WER (`coraal_pooled`) and `val-core/coraal/macro_p_err` the **macro** (`coraal`). The scorer logs `macro_p_err` only when all eight subsets have references and every CORAAL row has a known subset id; otherwise CORAAL stays missing in LF (coverage 2/3). The builder never rebuilds the macro from the subset rows, because they can all be present when the scorer withheld it (an unknown id). A supplied macro must equal the mean of the eight subsets when they are all given, which catches a pooled value passed as the macro. `val-core/openlong/macro_p_err` is only checked against the recomputed LF mean (a warning on mismatch).
- JSON (`--metrics`, `--baseline`): name the macro `coraal_macro` and the pooled WER `coraal_pooled`. A bare `coraal` key is accepted as the macro only with `"schema_version": 2`; without it the file is rejected, because older JSON stored the pooled WER under `coraal`.
- Lower-case `coraal_atl` ... and `coraal_u2` are separate region-only/U2 evaluation sources, not the subsets of the full CORAAL evaluation; they are never used for LF.

### HTML table

[scripts/render_openasr_html.py](./scripts/render_openasr_html.py) renders a workbook as a colored HTML comparison with English table content: the headline rows and the `EN-LB7`, `ML-LB` and `LF` tables, one gain column per model pair (all pairs for up to three models, e.g. A→B, A→C, B→C; otherwise A→X; override with `--pairs A:B,B:C`), and `--appendix` for the legacy sections. Gain cells read `WER old → new` with the gain `1 − new/old`; averages use matched coverage, and gains against column A are checked against the workbook's headline WERR. Use it as the default HTML table for OpenASR comparisons.

### Model information and dataset result files

- `model_info`: one row per baseline/model column, with `Model`, `Model path`, `Config`, `Node`, `Ray job ID`, `W&B URL`, `Code snapshot`, and `Scoring/data version`. Always fill `scoring_version` for new columns, naming at least the VoxPopuli variant and the ML scorer, e.g. `VoxPopuli full 628 (voxpopuli_cleaned_aa_v1_full_zip); ML legacy p_err + lb_p_err @7696cace21`. Results from the older 631-segment VoxPopuli jsonl (`*_presegment*`) must say `VoxPopuli presegmented 631` because they are not comparable to the full version. Older workbooks without this column are still accepted and get a blank value.
- `dataset_results`: one row per model and canonical dataset (including LB-only `hy_fleurs`, `hy_mcv`, `ur_fleurs`; CORAAL subsets share the `coraal` result file), with `Model`, `Dataset`, and `Result filepath`. Use the exact local or remote detailed-result file, such as `az://.../val_data_gen/<source>/0.jsonl` or `result_details.jsonl`, not just its parent directory or a metrics summary.
- Collect these fields from the actual run and artifact records. Leave unavailable fields blank; do not invent baseline checkpoint paths or paths for datasets that were not evaluated.
- Keep result paths associated with the correct model when extending a workbook. Existing metadata is preserved. Metric-only older workbooks with the current dataset layout can still be extended; their unknown metadata remains blank.

## Procedure

1. Determine the model label (e.g. `remax_qwen_bad_bracket_e1a@step80`).
2. Collect per-dataset metrics from one of:
   - **Ray job(s)**: `--from-ray <node> <job-id>`. Repeat for separate openasr / openasr_ml jobs. The script runs `brix ssh <node> -- ray job logs <id>` and parses `val-core/<dataset>/p_err/mean@1:<float>` or `val-aux/<dataset>/p_err/mean@1:<float>`, plus `val-core/<dataset>/lb_p_err/mean@1:<float>` for the ML-LB table and the CORAAL `p_err`/`macro_p_err`/subset lines described in [CORAAL inputs](#coraal-inputs). Prefer core when both namespaces occur for a dataset; do not substitute `val-aux/*/wer` for `p_err`.
   - **Text dump**: `--from-text <path>` containing lines like `val-core/ami_clean/p_err/mean@1:0.0705`.
   - **JSON**: `--metrics <path>` with `{"ami_clean": 0.0705, "lb:de_fleurs": 0.0177, "coraal_macro": 0.115, "coraal_ATL": 0.12, "coraal_pooled": 0.105, ...}` (fractions, not percent; prefix `lb:` marks leaderboard-metric values; see [CORAAL inputs](#coraal-inputs) for the CORAAL names). ML/OpenExt language-first names in either order (`fleurs_de` / `de_fleurs`, `fleurs_zh` / `zh_fleurs`, `aishell1_zh` / `zh_aishell1`) are accepted for logs and JSON, including baseline overrides.
3. Optionally pass `--extend-xlsx <prior.xlsx>` to append the new model as the next column after the existing baseline/model columns. Reports with the current English/ML layout but no OpenLong, OpenExt or OpenML-LB section can be extended: the missing sections are added while existing baseline/model values remain unchanged, including missing OpenLong/OpenExt baselines. Do not backfill the new default OpenExt baseline into an existing workbook. Rebuild from original candidate metrics to adopt the new baseline defaults. Other incompatible dataset layouts are rejected rather than misreading rows. Do not alias uncleaned English datasets to cleaned versions. Workbooks written before the LF table (2026-12-17, sheet `openasr`) have no CORAAL subsets or macro: their former `coraal` row is read as `coraal_pooled` (appendix), their LF CORAAL stays blank (coverage 2/3) unless the macro is supplied by rebuilding from the original metrics, and their English block is read into `EN-LB7` without LibriSpeech.
   Collect the new model's metadata and pass `--model-info <model.json>` and `--dataset-results <results.json>`:
   ```json
   {
     "model_path": "az://storage/container/model/global_step_80/qwen_hf",
     "config": "recipe/phimm/config/eval/eval_openasr.yaml",
     "node": "verl-n1-i4",
     "ray_job_id": "raysubmit_example",
     "wandb_url": "https://wandb.example/project/runs/example",
     "code_snapshot": "commit-id"
   }
   ```
   The separate result-path JSON maps canonical dataset names (or supported ML aliases) to exact files:
   ```json
   {"ami_clean": "az://storage/container/results/ami/0.jsonl", "de_fleurs": "az://storage/container/results/de_fleurs/0.jsonl"}
   ```
4. Run [scripts/build_openasr_xlsx.py](./scripts/build_openasr_xlsx.py). Output defaults to `tmp/openasr_report/<label>.xlsx`. For the HTML table run [scripts/render_openasr_html.py](./scripts/render_openasr_html.py) `<xlsx> --out <html>`.
5. Reopen the workbook and verify every eligible dataset has a WERR formula and every eligible average has a numeric WERR. Verify all sheets (the `headline` rows must match the `avg` rows of `EN-LB7`, `ML-LB` and `LF` and the appendix averages), the LF coverage (a CORAAL macro only where `macro_p_err` was logged or supplied, never a pooled value), the model identity/path, and each supplied dataset result filepath; when extending, verify the earlier models' metadata is unchanged. Do not post-process delta cells into blanks. Refresh an existing report if its deltas were previously withheld.

### English dataset names

Collect English metrics and dataset-result keys under their exact canonical
names, including `ami_clean`, `gigaspeech_clean`, and `spgispeech_clean`.
LibriSpeech (`ls_clean` / `ls_other`, report names `librispeech-clean` /
`librispeech-other`) is no longer reported or evaluated in OpenEN (2026-12-17); such
inputs are accepted and dropped, including from result-path metadata. The user-confirmed alias `earnings22-cleaned-aa`
maps to `earnings22-cleaned-aa-chunked`. Other English names retain their exact identities.
Keep the exact detailed-result filepath unchanged, independently of the metric
key. Verify the input names against the effective evaluation YAML before building
so a naming mismatch is resolved rather than reported as missing evaluation.

Before delivery, inspect the `ami_clean`, `gigaspeech_clean` and `spgispeech_clean` rows of
`EN-LB7` in every evaluated model column: completed values,
eligible WERR formulas and result paths must be present. The English average includes only the seven leaderboard public sets (EN-LB7).
Missing baseline scores remain blank and average WERR uses matched coverage.

### VoxPopuli version

`voxpopuli-cleaned-aa` now points at the unsegmented 628-row jsonl
`az://orngwus2cresco/data/boren/data/Evaluation/ArtificialAnalysis_full/VoxPopuli-Cleaned-AA/voxpopuli_cleaned_aa_v1_full_zip.jsonl`
(the leaderboard's ground truth). Earlier runs used the 631-segment
presegmented version under the same data_source name. Record the version in
`scoring_version` and do not compare full-version results with presegmented
results (including the r2611v1 baseline value) without saying so.

### Required delta handling

- WERR/gain is always relative: `1 - B/A`. In prose write `WER A → B（收益 1−B/A）`; never report absolute-point differences as gains. Report timestamps in Seattle time labelled PST.
- Use the supplied `r2611v1` baseline by default. Missing checkpoint or scoring metadata must not suppress WERR or cause notes or comments to be added.
- Never fill missing candidate metrics from the baseline. A dataset WERR is unavailable only when either value is missing or the baseline is zero; leave that delta blank without a note or comment. A zero candidate against a positive baseline is a valid 100% WERR.
- For English, LF and language average deltas, use the same intersection of available datasets for baseline and candidate: `1 - mean(candidate_common) / mean(baseline_common)`. For overall ML and OpenExt WERR, first compute each language mean over its matched datasets, then average those unrounded means with equal language weights on both sides. Do not average individual WERR values or compare means with different coverage. Displayed means summarize each column's available datasets with the same aggregation rules.
- Verify both positive and negative deltas, all model columns when extending a workbook, missing/zero-baseline handling, and matched-coverage averages. Preserve percentage formatting and the zero-centered WERR color scale.

## Examples

```bash
/home/boren/.virtualenvs/openai/bin/python \
  .github/skills/openasr-report/scripts/build_openasr_xlsx.py \
  "remax_qwen_bad_bracket_e1a@step80" \
  --from-ray verl-n1-i4 raysubmit_XJKM1qFA9ZisBfgz \
  --from-ray verl-n1-i12 raysubmit_yzwjKruFFcAq4Tuh \
  --model-info tmp/model_info.json \
  --dataset-results tmp/dataset_results.json \
  --out tmp/openasr_report/remax_qwen_bad_bracket_e1a_step80.xlsx
```

Extend an existing xlsx with another model column:

```bash
/home/boren/.virtualenvs/openai/bin/python \
  .github/skills/openasr-report/scripts/build_openasr_xlsx.py \
  "new_model@step100" \
  --metrics tmp/wer.json \
  --model-info tmp/model_info.json \
  --dataset-results tmp/dataset_results.json \
  --extend-xlsx tmp/openasr_report/prior_report.xlsx \
  --out tmp/openasr_report/combined.xlsx
```

Render the colored HTML table (A→B, A→C, B→C for three models):

```bash
/home/boren/.virtualenvs/openai/bin/python \
  .github/skills/openasr-report/scripts/render_openasr_html.py \
  tmp/openasr_report/combined.xlsx --title "OpenASR: seed vs candidates" \
  --out tmp/openasr_report/combined.html
```

## Baseline

Column `A` defaults to **r2611v1**, using the user-supplied table headed
“2611 s2 / shadow” on 2026-11-09. Values below are percentages; the builder
stores fractions. This replaces the 2609r2 defaults for newly built reports.
No checkpoint path, scoring configuration, or detailed-result paths were supplied;
leave those metadata fields blank. Do not infer a checkpoint step or claim
independently verified scoring equivalence.

| Dataset | WER |
| --- | --- |
| ami_clean | 6.68% |
| earnings22-cleaned-aa-chunked | 5.26% |
| gigaspeech_clean | 7.36% |
| monsoon_en_in | 3.03% |
| spgispeech_clean | 2.10% |
| voxpopuli-cleaned-aa | 1.49% |
| urgent2024 | 9.85% |
| de_fleurs | 2.57% |
| de_mcv | 1.92% |
| es_fleurs | 2.60% |
| es_mcv | 2.19% |
| es_mls | 2.64% |
| fr_fleurs | 3.43% |
| fr_mcv | 4.19% |
| fr_mls | 2.37% |
| hy_fleurs (supplementary) | 6.38% |
| hy_mcv (supplementary) | 11.90% |
| monsoon_hi_in | 8.61% |
| it_fleurs | 1.46% |
| it_mcv | 1.82% |
| it_mls | 4.04% |
| nl_fleurs | 4.01% |
| nl_mcv | 1.68% |
| nl_mls | 3.82% |
| pt_fleurs | 3.18% |
| pt_mls | 5.75% |
| earnings21 | 9.21% |
| earnings22 | 10.05% |
| coraal (CORAAL macro; supplied as coraal_avg) | 13.02% |
| zh_fleurs | 2.97% |
| zh_aishell1 | 8.45% |
| vi_fleurs | 4.19% |
| vi_mcv | 8.12% |

The four OpenExt baseline scores were supplied on 2026-11-12. OpenExt includes
only Chinese and Vietnamese. Exclude `eslo_telephony_fr` and `accueil_ubs_fr`
from the workbook, result-path metadata, and averages, including when extending
a workbook that previously included these French expansion rows.
OpenExt baseline means are **5.71% zh**, **6.155% vi**, and **5.9325% overall**
(displayed as **5.71%**, **6.16%**, and **5.93%**). Compute these from the
unrounded dataset scores rather than hard-coding summaries. Overall WERR
includes only languages and datasets shared with the baseline. The YAML's exclusion from
established headline averages does not exclude these datasets from their own
OpenExt summary.

ML corpus-first input names (`fleurs_de`, `mcv_de`, etc.) map to the
language-first names above. The supplied `coraal_avg` is the CORAAL macro (mean
of the eight subset WERs), confirmed by the owner on 2026-12-17; it goes to the LF
`coraal (macro)` row. r2611v1 has no pooled CORAAL or subset scores, so its
appendix `coraal (pooled)` cell is blank and the legacy pooled LF mean covers
Earnings21/22 only.
The user explicitly confirmed that the supplied `spgispeech` score belongs
to `spgispeech_clean`; this confirmation applies to this baseline and does not
introduce a general English dataset alias. The Armenian scores are preserved
in `BASELINE_SUPPLEMENTARY_METRICS`; the legacy OpenML section keeps its
seven-language layout (de/es/fr/hi/it/nl/pt) and has no Armenian rows. Armenian
and Urdu appear only in OpenML-LB. r2611v1 has no `lb_p_err` scores, so the
OpenML-LB baseline column is blank and LB WERR stays blank unless a baseline
with LB metrics is supplied via `--baseline` (keys `lb:<ds>`). Do not copy the
legacy or supplementary scores into LB rows.

`urgent2024_clean` is excluded from the report, including result-path metadata
and averages, even when supplied as input. Extending an older report with that
row removes it while preserving the other dataset metrics and metadata.
The user confirmed that `earnings22-cleaned-aa-chunked` and
`earnings22-cleaned-aa` identify the same cleaned Earnings22 dataset, including
the former `earnings22_cleaned_aa` row. Keep the supplied **5.26%** baseline
only in the English section under `earnings22-cleaned-aa-chunked`. Exclude
`earnings22_cleaned_aa` from OpenLong, result-path metadata, and averages,
including when extending an older report. Preserve the remaining dataset
metrics and exact result paths.

The user supplied summary percentages of **4.41% English**, **3.92% ML**,
**3.48% ML without Armenian**, and **10.76% OpenLong**. Preserve these as
source summaries, not extra dataset metrics or hard-coded workbook averages.
Recompute displayed averages from available dataset scores at full precision.
The canonical ML average continues to average the seven unrounded language
means, giving **3.82%** for r2611v1; the supplied ML summaries use a different
aggregation and must not replace this calculation. `avg (LF)` gives
**10.76%** = (9.21 + 10.05 + 13.02) / 3 across `earnings21`, `earnings22` and the
CORAAL macro, with coverage 3/3. Extending older workbooks drops the redundant
OpenLong `avg0` row. English
previously averaged nine datasets including LibriSpeech clean/other (1.18% / 2.70%,
giving the supplied **4.41%**); LibriSpeech is no longer reported, and the EN-LB7
average gives **5.11%** for r2611v1.
Use matched coverage for all average WERR calculations as described above.

Use these supplied scores for WERR even when full baseline provenance is
unavailable. To use another baseline, pass `--baseline <json>` and
`--baseline-label <name>`.

When extending a workbook, preserve its existing baseline identity, dataset
values, and metadata; recompute summaries and WERR with the current aggregation
rules. Rebuild from the original candidate metrics to replace a historical
baseline with r2611v1. Existing reports are not rewritten by this default update.

## Python Environment

Use `/home/boren/.virtualenvs/openai/bin/python`; the system Python lacks `openpyxl`.
