# Saved locale-average presentation

Render complete locale averages from a saved canonical inhouse Tier comparison.
This command never decodes, scores, submits jobs, or changes canonical inputs.
Reference is the baseline; the only displayed metric is Repro RER (%). TER and
EER remain separate. The final Average is the arithmetic mean of unrounded
locale RERs within each Tier and metric, not RER of pooled error rates.
Pending locale coverage keeps the overall Average pending.

```bash
python plugins/phimm/scripts/inhouse_dtest_tiers/presentation/render_locale_average_tables.py \
  --input /path/to/report/comparison_raw.json \
  --preferences /path/to/report/presentation_preferences.json \
  --groups /path/to/groups.json \
  --output /path/to/new-output-directory
```

The output directory must be new. Groups map display labels to canonical Tier
identities, for example `{"T1": {"tier": "Tier1"}, "T2": {"tier": "Tier2"},
"T3": {"tier": "Tier3"}, "T4": {"tier": "Tier4"}}`.
Preferences may contain an empty `display_score_overrides` list or explicit
rerun selections pinned to comparison SHA256 and CPU summary fingerprint.
Each override requires unchanged dataset identities and references, completed
coverage, and native/CPU verified saved scores. Original scores remain in the
display evidence; the canonical source is unchanged.

Outputs include one PNG per selected group, a numerically verified Excel workbook, CSV/JSON
rows, the complete display comparison, and source/figure hashes in evidence.json.
`coverage` and `unique_locale_metric_means` count locale rows, excluding the
additional overall Average rows.

To package the verified figures in a PDF and Markdown report (requires PyMuPDF
and Pillow, in addition to Matplotlib and openpyxl):

```bash
python plugins/phimm/scripts/inhouse_dtest_tiers/presentation/build_report.py \
  --tables /path/to/verified-tables \
  --full-history /path/to/comparison_full_history.xlsx \
  --config-diff /path/to/config_diff.json \
  --output /path/to/new-report-directory
```

The report supports any nonempty subset of T1/T2/T3/T4 and retains its PNGs unchanged, splitting long figures across A4
portrait pages, renders every PDF page for visual review, and preserves both
the RER-only workbook and full comparison history. Review `pages/contact_sheet.png`
and dense pages before publishing. Report generation never changes experiment state.
