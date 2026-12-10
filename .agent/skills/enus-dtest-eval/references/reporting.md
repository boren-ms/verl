# Baseline report and deterministic table helper

The helper aggregates finalized summaries. Native success, reference/entity/
prompt/context audits and durable copy checks remain the evaluation stage's
responsibility. Disclose user-accepted missing native proof; never forge flags.

`scripts/compare.py` accepts a JSON request with the baseline first:

```json
{
  "title": "EN-US dtest | Verb",
  "cases": [
    {
      "label": "Baseline",
      "summary": "/absolute/summaries/baseline.json",
      "parent_counts": "/absolute/summaries/baseline_parent_counts.json",
      "verification": "/absolute/artifacts/baseline/verification.json",
      "identity": {"model_uri": "exact checkpoint URI", "context": "disabled"}
    },
    {
      "label": "Ctx RL with ctx",
      "summary": "/absolute/summaries/ctx_rl.json",
      "parent_counts": "/absolute/summaries/ctx_rl_parent_counts.json",
      "verification": "/absolute/artifacts/ctx_rl/verification.json",
      "identity": {"model_uri": "exact target URI", "context": "generated history2, chain -1"}
    }
  ],
  "caveats": []
}
```

Add targets for no-context, histories or checkpoints. Paths resolve relative
to the request. Record model/style/context/limits/decoder identities; resolved
configs remain authoritative for the full report's configuration diff.

Summary schema (existing finalized Verb summaries use this):

- `complete: true`, `new_native_counts_matched_cpu_rescore: true`,
  `primary_aggregation: equal_dataset_mean`, `prompt_style`, `reference`,
  `scorer_sha256`, nonempty local `source_sha256` mapping.
- Unique `datasets` rows: dataset, parents, segments, dter_n_err, dter_n_ref,
  ter; annotated five also have eer_n_err, eer_n_ref, eer. Rates are fractions.
- Cached `suites.*.average_*` values are cross-checked, never arithmetic inputs.
- Parent-count JSON list: stable (dataset,id), segments, reference_sha256,
  hypothesis_sha256 and corresponding error/ref counts.
- Verification JSON: `datasets` with dataset and manifest_sha256.

The helper compares manifests and per-parent reference fingerprints across
cases, validates canonical counts, recomputes rates and checks parent sums.
It requires finalized fixed-native results. For legacy corrected results or
accepted evidence gaps use a transparent derived schema/report adaptation;
never set a fixed-native-match flag for known wrong historical native counts.

Run with a uv-managed environment containing matplotlib/openpyxl:

```bash
skill_dir=/path/to/enus-dtest-eval
uv run --no-project --python /path/to/environment/bin/python python \
  "$skill_dir/scripts/compare.py" \
  --request /absolute/request.json --output /absolute/new-report-tables
```

Outputs: ter.png, eer.png, matching CSVs, comparison.xlsx (TER/EER/RawCounts/
Sources sheets), comparison.json with full precision, identities, reference/
manifest fingerprints, caveats and source hashes. Workbook numeric readback
is checked. Input artifacts, old states, pools and timers remain read-only;
the output directory must not exist.

The figures and TER/EER worksheets use the openasr-report focused orientation:
experiment rows, five dataset columns, Average TER/EER (equal mean), and one
baseline-relative TER/EER RR column. Light-blue headers, green mean column,
zero-centered RR colors, aligned percentages and best rates in bold keep the
tables compact. Images render reopened workbook values. Dataset-level RR
remains in comparison.json, not repeated below each error-rate cell.

## Full report and presentation

Use report-experiment for compact PDF and evidence. Include:

- Exact baseline/targets; difference-only effective config table and
  config_diff.json, shared controls separately.
- Separate TER5 and EER5 tables with baseline values, all requested target
  values/RR and one equal-five-dataset-mean row. Split wide targets across
  readable figures retaining baseline each time.
- Display/Verb: one request per style, same model/context pairs and references;
  four compact figures when requested (TER Display/Verb, EER Display/Verb).
  Never use Display baseline values in a Verb baseline column.
- Raw counts, checkpoint/manifest/scorer/source hashes, reused-output paths,
  native proof, audits and durable receipts. Preserve original hypotheses and
  contexts; track reporting/delivery fingerprints separately from observations.
- PDF sections: configuration differences, Validation (suite tables),
  Reward-core N/A. Inspect rendered pages and check all figures/claims against
  raw evidence before delivery.

State observed tradeoffs, not causal explanations from multivariable changes.
Verb training style is a plausible explanation for style effects, not proof.
Report dataset regressions even when means improve. Use the user's language,
English figure labels, two-decimal percentages and inline images; retain raw.
