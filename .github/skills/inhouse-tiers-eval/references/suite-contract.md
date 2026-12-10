# Suite and scoring contract

The current supplied 2611-stage3-v2 reference catalog contains:

| Tier | TER datasets | EER datasets | TER/EER union decodes |
|---|---:|---:|---:|
| Tier1 | 45 | 44 | 73 |
| Tier2 | 48 | 48 | 80 |
| Tier3 | 59 | 22 | 65 |
| Tier4 | 58 | 3 | 58 |
| All | 210 | 117 | 276 |

These are dataset counts, not result-table row counts (which also contain
locale averages). Derive and verify counts from the pinned catalog; a different
catalog revision needs explicit provenance rather than a silently changed suite.
TER/EER membership differs. Shared members decode once per Tier/setting;
annotated EER applies only to members explicitly listed in the EER suite.

Inputs under `plugins/phimm/scripts/inhouse_dtest_tiers/`:

- `reference_ter.tsv`, `reference_eer.tsv`: exact supplied rows/averages, rounded
  to two decimal places. They describe the reference, not a new measured run.
- `catalog.json`: Tier, report locale, actual data/scoring locale, source and
  reference manifests, TxFlow, language, metric membership, reference labels,
  and prepared-manifest hash/count bindings when available.
- `generate.py`: maps MoE batch metadata and generates presets. Its global
  model/output constants and fixed prompt behavior must be inspected before use.
  Do not regenerate a bound catalog with `--moe-root`: that loses derived-source
  and authorized reference-revision bindings.

Default established recipe: standalone Display task, each source language hint,
no context, greedy decoding, no adapter, max 60-second existing clips. Resolve
the actual requested checkpoint; do not infer Step40 from old filenames. Apply
explicit locale/script hints through `add_task_info.locale` and the production
prompt builder; a fixed `post_process` prompt must not overwrite those hints.
Verify the fully composed prompt of every parent against the intended recipe.
Record an original-prompt comparison as its own lineage when requested.

Source language, report locale and scoring locale are distinct. Read locales
from source rows (ar-SA folders may contain ar-BH rows). Preserve sr-RS routing;
TER's established ha-NE -> ha-NG alias follows MoE. Support multiword language
names without treating them as code-switch lists. Keep DisplayTranscription
and original Transcription independently pinned; do not rewrite references to
improve measured recognition.

Production metrics: fixed thread-local disfluencytolerant TER **2.22.1**, and
strict nondisfluency DisplayTranscription EER via SpeechInsight **2.28.4**.
Record exact scorer code/dependency versions. Score raw saved segment outputs
through the production parsing path once, not already parsed display text a
second time. Compare all per-parent integer errors/denominators with native
counts. A backend-proven zero denominator can retain nonzero errors; its
individual ratio remains undefined, while those counts remain in the full
dataset sum. Do not drop that parent or invent a zero rate.

Audio identity includes original bytes, sample rate, selectors, channel policy,
boundaries and segment order. Do not assume 16 kHz sources: Kyrgyz data in the
completed run included 8 kHz input. Preserve the production loader's default
resampling and explicit augmentation semantics. A diagnostic does not establish
a recognition improvement without a controlled measured comparison.

Aggregation:

1. Dataset rate = summed parent errors / summed parent reference units.
2. Locale rate = arithmetic mean of the exact selected dataset rates within
   **Tier + locale + metric suite**; require complete suite coverage.
3. Use the supplied locale reference average as provided; retain the mean of
   rounded component reference rows separately and disclose discrepancies.
4. Locale RER (%) = `(Reference - Repro) / Reference * 100`; positive is better.
   A zero baseline yields undefined RER, never infinity or zero by convention.
5. Tier **Average RER** = equal mean of all unrounded locale RERs in that Tier
   and metric. It is not pooled count RER or RER of averaged rates. If any
   required locale is Pending or has undefined RER, keep Average unavailable
   with its reason; never silently exclude it.

Preserve full raw counts/rates, original dataset rows, selected rerun rows and
reference source hashes even when the displayed tables show only RER. Matching
dataset names do not prove historical checkpoint, reference revision, prompt,
scorer or VAD parity; disclose unverified dimensions.
