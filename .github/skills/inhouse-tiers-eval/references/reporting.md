# Saved-score comparison and report

Resolve the selected Tier set, exact canonical catalog, source summaries,
baseline identities and saved presentation preferences. Check successful CPU
receipts, summary `fingerprint` (not summary file SHA), per-parent native-count
verification, source hashes and terminal evidence. Missing or partial inputs
remain Pending. Report-only work never restarts GPU/CPU/preparation operations.

## Canonical and presentation layers

1. Generate a fresh canonical comparison from the verified summaries. The
   repository helper `compare.py --run-root ROOT --output NEW_PASS` supports this
   after its adjacent catalog is bound to the exact run selection. It renders
   legacy four-Tier status sheets/titles; adapt the output for selected-Tier
   coverage and actual model identity rather than claiming unselected Tiers are
   required Pending work. Preserve all requested dataset rows and exact supplied
   reference averages. Do not overwrite another model's canonical report.
2. Verify dataset rates, equal-dataset locale means, coverage and RER against raw
   counts and reference rows. Retain the full canonical workbook even when the
   inline view has only means. Preserve historical original/rerun comparisons
   separately when selecting corrected scores.
3. Use planner `groups.json` (T1/T2/T3/T4 subset) and preferences, or existing
   explicit preferences, with the portable renderer:

   ```bash
   uv run --no-project --python /path/to/verl/.venv/bin/python \
     /path/to/verl/plugins/phimm/scripts/inhouse_dtest_tiers/presentation/render_locale_average_tables.py \
     --input /pass/comparison_raw.json --groups /planning/groups.json \
     --preferences /planning/presentation_preferences.json --output /new/tables
   ```

   Default tables show **all locale averages**, only `Locale` and `Repro RER %`,
   separate TER/EER panels, two decimal places, positive-better colors and a
   final equal-locale **Average** for each metric. No absolute-RER filter, raw
   WER/error-rate columns or T2-1..T2-4 groups. Keep undefined RER unavailable
   (with a reason); do not average a zero reference or exclude it implicitly.
4. Score corrections require explicit selection of a verified saved rerun,
   matching dataset/reference identities, comparison SHA and CPU fingerprint.
   Use `apply_display_score_overrides.py` through the renderer. Preserve the
   original canonical data and describe exactly which locales were overridden.
   A status/preflight success does not constitute a completed score correction.

## PDF and evidence

Use `report-experiment` for evidence-backed documents; this standalone workflow
has no training trajectories or reward-core unless supplied independently.
Do not launch work to manufacture those sections, or route inhouse suites
through an OpenASR catalog. Use a stable report root and NEW refresh directory.

The portable `presentation/build_report.py` packages any selected-Tier figure
set and verifies final Average rows and figure hashes. Its inputs are:

- `--tables`: renderer directory including numeric-verified Excel/JSON/evidence.
- `--full-history`: complete workbook with all requested dataset rows and any
  original/rerun history, generated before packaging (a canonical workbook is
  sufficient when there is no rerun).
- `--config-diff`: JSON list of actual difference/unresolved rows; each row
  contains `setting` and named comparison values, for example
  `{"setting":"Prompt", "Reference":"Unknown", "Repro":"Display + locale hint"}`.
  Include sources in evidence, shared controls separately, and no fabricated
  differences. An empty list means no differences supplied, not proved parity.
- `--output`: new report refresh directory.

Deliver `report.pdf`, `report.md`, `comparison.xlsx` (locale RER), full-history
workbook, `config_diff.json`, `evidence.json`, figure/data files and reproducible
generators/configs. Record target/reference/model/prompt/context/scorer revisions,
original and displayed fingerprints, hashes, transformations, selected coverage,
source limitations and PDF render verification. Do not inherit historical
Step40/zh-TW/producer-hash caveats as facts for unrelated runs: use observed
provenance and mark unavailable comparisons Unknown.

Reload workbook cells numerically and verify every locale and Average against
unrounded data. Open all selected-Tier figures and all PDF pages (contact sheet
plus dense pages at readable size); ensure long Tier4 panels split without
clipping. Pending or undefined averages must remain visible as such. Renderer
success alone is not visual verification. Update verification state only after
actual inspection; preserve the last good report on failed refreshes.

## Notes and visible delivery

Follow `obsidian-research-notes` to update the same detailed comparison note and
daily homepage, unless opted out. Copy assets with working dependencies, embed
selected Tier figures near the findings, link PDF/workbooks/evidence, preserve
historical lineages and unrelated content, and verify links resolve. Record a
missing vault handoff as incomplete rather than silently claiming publication.
Vault/code commit or push requires the user's request.

In Chat embed every selected-Tier figure with absolute paths and link PDF and
workbooks; show actual config differences inline when available. State which
results changed, what remains Pending and the main comparability limits.
Track prepared, visually verified and visibly delivered reports separately;
do not advance delivered fingerprints merely because files were written.
