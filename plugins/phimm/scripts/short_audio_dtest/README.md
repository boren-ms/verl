# ShortAudio DTEST reproduction

This suite contains exactly the 12 datasets in `reference.tsv` (11 locales;
en-US has two datasets), using the 2611S3A merged step-40 HF model pinned in
`catalog.json`. It is independent of the OpenASR and multilingual Tier suites.

The original data is MoE's
`users/ruchaofan/Evaluation/InhouseASR_2605/ShortAudio/`, verified on
`https://highperf01eus2.blob.core.windows.net/data`. Only the selected
locale/dataset directories are copied, through `orngtransfer/data/speech/`, to
`az://orngwus2cresco/data/speech/` at the same relative paths. Original audio and
`test.jsonl` files remain unchanged. The source checkout was MoE
`fa0fe75ffbb28397058a3fa96a2842de6540b889`; its evaluation entry point is
`scripts/audio_eval/run_inhouse_asr_2605.sh` with `ShortAudio/<locale>`.

Derived manifests live at
`az://orngwus2cresco/data/boren/data/Evaluation/short_audio_dtest_20261208_v1/`.
They preserve every UUID and original DisplayTranscription, including numeric
strings. Empty lexical references in Japanese/Korean are retained as metadata;
they do not remove recordings. `catalog.json` pins both original and derived
manifest hashes and counts (11,798 recordings).

The current dataset configuration is `catalog_compact.json`, with the
loader preset `short_audio` and evaluation preset `eval_short_audio`.
Its JSONL contents are the corrected `moe_refs_v2` version;
`catalog_moe_refs_v2.json` preserves the previous data-source names. It reuses ten v1 manifests and replaces
only Japanese (52) and Korean (2,000) with versioned JSONL at
`az://orngwus2cresco/data/boren/data/Evaluation/short_audio_dtest_20261208_moe_refs_v2/`.
The `source/` files fill `Transcription` from the audited historical MoE TSV
reference column; `derived/` files fill `entity_transcription` and point to
the corrected source. These are Display references authorized by the user,
not recovered lexical annotations. UUIDs, order, audio and Display text are
unchanged. `reference_update_receipt.json` pins old/new manifest and input TSV
hashes. The v1 catalog remains pinned; the historical GPU presets are archived with the run evidence, outside the active configuration tree.

Rebuild/publish this correction after the original preparation:

```bash
python plugins/phimm/scripts/short_audio_dtest/update_moe_refs.py \
  --cache-dir tmp/short_audio_dtest_2611s3a_20261208 \
  --historical-artifacts tmp/short_audio_dtest_2611s3a_20261208/historical_reference_search/discovered_shortaudio_metrics \
  --output tmp/short_audio_dtest_2611s3a_20261208/dataset_moe_refs_v2 --publish
```

For a future loader preflight, select both
`--config-name eval_short_audio` and
`--catalog plugins/phimm/scripts/short_audio_dtest/catalog_compact.json`.
This data correction does not require rerunning the completed GPU submission
or CPU scores: corrected references exactly equal the verified v4 scoring TSVs.

Compact data-source names are `short_<locale>` (lowercase with underscores),
with `short_en_us_sil` for the English long-tail-silence set. The reward map
uses the same names. Only `entity_transcription` is listed in `extra_keys`:
`id` and `language` are added automatically, and audio paths stay at the top
level. Single-recording examples do not need segment/grouping provenance in
`extra_info`; provenance remains pinned in the JSONL/catalog.
`output_locale` is optional and retained only for zh-TW, where it preserves
MoE's `Taiwanese` target label. Other locales use the default language label.

Verify the reference mapping with MoE's executable implementation rather than
an independently rewritten converter:

```bash
python plugins/phimm/scripts/short_audio_dtest/audit_moe_protocol.py \
  --cache-dir tmp/short_audio_dtest_2611s3a_20261208 \
  --moe-root /home/boren/code/MoE \
  --output tmp/short_audio_dtest_2611s3a_20261208/moe_code_protocol_v1
```

This loads and snapshots MoE's `scripts/audio_eval/run_SI_local.py`, runs its
`result2tsv` on the versioned source JSONL and saved S3A hypotheses, and compares
every TSV field with the scored WER/TER/DTER inputs for all 11,798 UUIDs.
MoE selects `Transcription` for WER (`GetMetrics -d`) and
`DisplayTranscription` for TER/DTER (`getdfmetrics ter`, respectively
`nondisfluency`/`disfluencytolerant`). Scorer commands are intercepted, so the
audit does not rerun scoring. Agreement here verifies input construction and
reference selection; it does not establish historical decoding or score parity.

The recipe uses Display prompts, known language, locale script/output labels,
greedy decoding, one sample, no history, no new LoRA and no training/resume.
Full audio, including trailing silence, is retained. The source MoE Smart VAD
returns the whole recording when duration is at most 30 seconds; verify every
audio header meets that condition before submission. Audio exceeding this
limit requires explicit segmentation preparation, never silent truncation.
Historical decoding/scorer settings were not included with the supplied scores,
so these settings are explicit reproduction choices.

After source transfer, regenerate and verify the manifests:

```bash
uv run --no-project --python .venv/bin/python \
  plugins/phimm/scripts/short_audio_dtest/prepare.py \
  --cache-dir tmp/short_audio_dtest_2611s3a_20261208 --publish
```

Existing published derived files are immutable: preparation refuses a changed
readback. Preparation writes the original catalog and manifests only. Run
`update_moe_refs.py` as shown above to generate the current configurations:
`config/data/val_data/inhouse/short_audio.yaml` and
`config/v2611_dev/eval/eval_short_audio.yaml`, relative to the phimm recipe.
Obsolete presets are archived outside the active configuration tree. Follow
`remote-development` for exact pool admission, occupancy checks, source
synchronization and editable registration. For a future evaluation on an
allocated single node:

```bash
python plugins/phimm/scripts/short_audio_dtest/prefetch.py \
  --source-audit /root/data/short_audio_dtest/audio_header_audit.json \
  --output /root/data/short_audio_dtest/audio_cache.json
python plugins/phimm/scripts/short_audio_dtest/preflight.py \
  --runtime --output /root/data/short_audio_dtest/preflight.json
```

The original submission `short-audio-s3a-20261208` already succeeded. Do not
submit it again; a future independent evaluation needs a new submission ID
and `--config-name eval_short_audio`.

Download the task's original `audio_header_audit.json` from its preparation
evidence Blob directory before prefetch. Prefetch checks original and derived
manifest SHA, every cached audio header and duration, and matches source
frames, sample rate, channels and first-4096-byte SHA when that audit is supplied.
Preflight checks all
loaded UUIDs/references/prompts, one decoded audio per dataset, model weight
headers and file lengths (single-file or sharded), locale scorer self-checks, one Ray GPU node with eight
GPUs and no competing Ray work. Record separate evidence for complete audio
header coverage and transferred file counts/bytes. A successful preflight or
submission is not a completed evaluation.

Evaluation artifacts are written beneath
`az://orngwus2cresco/data/boren/outputs/v2611_eval/short_audio_s3a_20261208/`,
including combined and per-dataset `val_data_gen/0.jsonl`. After the exact Ray
submission succeeds, preserve its terminal receipt as JSON with
`submission_id` and `status`, collect the combined details, and run:

```bash
python plugins/phimm/scripts/short_audio_dtest/replay.py \
  --details /root/data/short_audio_dtest/0.jsonl \
  --terminal-proof /root/data/short_audio_dtest/terminal.json \
  --output /root/data/short_audio_dtest/replay
```

Replay requires exact UUID coverage and unchanged references. It runs the pinned
SpeechInsight 2.28.4 `GetMetrics -d` corpus Display WER scorer with each source
locale, original lexical `Transcription` as reference, and display hypothesis.
It saves TSV inputs, commands and complete scorer output. Empty lexical references
(ja/ko) retain every UUID and native DTER but leave corpus WER Pending; supplying
DisplayTranscription to `-d` is invalid. The parser derives WER from integer edit
and reference-word counts, and rejects normalization failures even with exit 0.
Run `wer_resources.py --output /root/data/short_audio_dtest/wfst_receipt.json`
first, with the archived receipt downloaded to that path when reproducing,
to supplement missing locale WFST resources without changing the pinned
executable; the receipt records the source and every file SHA. Successful CPU
scoring receipts are reused only when input, binary, command and resource hashes
match. Native DTER
is retained separately, using summed errors/reference units. Do not compare
mean utterance rates or call DTER WER. The supplied reference has no scorer
receipt, so report both metrics with their names until its original metric is
established. Preserve outputs through Blob before pausing this task's exact pool.

After downloading the exact original/derived manifests, combined/per-dataset
outputs and replay artifacts into the run directory, run `audit_results.py
--run-dir tmp/short_audio_dtest_2611s3a_20261208` locally. It verifies all
11,798 UUIDs and refs, identical per-dataset/combined outputs, native corpus
DTER totals, and complete SpeechInsight UUIDs and saved artifact hashes for
each scored dataset. Pending lexical-reference sets are retained explicitly.

Generate the workbook, workbook-derived table image, evidence and two-page
A4 landscape PDF locally after downloading `replay/summary.json`:

```bash
uv run --no-project --python .venv/bin/python \
  plugins/phimm/scripts/short_audio_dtest/report.py \
  --summary tmp/short_audio_dtest_2611s3a_20261208/replay/summary.json \
  --output tmp/short_audio_dtest_2611s3a_20261208/report
```

Omitting `--summary` produces an explicitly Pending report with no measured
scores. The generator verifies all 12 identities/counts/hashes, reads back
every saved workbook value, checks PDF text and renders both pages for review.

Only the supplied `2611-stage2-v2 (2611s3a)` column is the comparison reference.
The original table is retained for provenance; Shadow Run is outside the
comparison scope and is omitted from reports. The supplied Average label says
11 sets but lists 12 scores: the 12-set reference mean is 8.6616667%, agreeing
with 8.66%. Do not select a subset to force agreement. A new suite mean
requires all 12 results.

## Independent TER/DTER reconciliation

MoE's `run_SI_local.py -m ter` calls `getdfmetrics ter --ter_type
nondisfluency`; `-m disfluencytolerant_ter` calls the same CLI with
`--ter_type disfluencytolerant`. Both require the original
`DisplayTranscription`, which is present for every recording in this suite.
The missing Japanese/Korean lexical references therefore do not block TER or
DTER. Both metrics count capitalization, punctuation and ITN differences by
default and can exceed 100% on one-token utterances; neither is Display WER.

After the existing GPU submission succeeds, independently replay both exact
MoE CLI modes on the saved outputs (CPU only):

```bash
python plugins/phimm/scripts/short_audio_dtest/ter_replay.py \
  --details /root/data/short_audio_dtest/0.jsonl \
  --terminal-proof /root/data/short_audio_dtest/terminal.json \
  --output /root/data/short_audio_dtest/ter_replay
```

This verifies all manifest hashes and UUIDs before scoring, saves input TSVs,
commands, complete `TERResponse.json` files and hash receipts, checks corpus
counts against every utterance, and compares independent corpus DTER with the
native summed counts. Successful receipts are reused after fingerprint and
artifact checks. `summary.json` records per-dataset reference deltas and exact
agreement at the reference table's two-decimal precision. A numerical match
alone does not establish historical metric equivalence: the original reference
metric/scorer receipt is still required. Preserve discrepancies rather than
changing references or metric options to force agreement.

MoE also has a distinct online reference contract: when `txflow_id.txt` is
present, `SI/Get_metrics_with_si.py` selects `SI/txflow.json`, whose
`use_txflow_as_groundtruth` is true. That path resolves official TxFlow
references instead of the exported local reference column. The historical
table's SI result and reference version have not been supplied; local manifests
must not be assumed identical to that official snapshot. An official reference
snapshot can be added as a separately versioned scoring input after an exact
UUID audit, without modifying the original or derived manifests.

Download the replay through BBB, then add
`--ter-summary tmp/short_audio_dtest_2611s3a_20261208/ter_replay/summary.json`
to the report command above. The report keeps TER, DTER and Display WER in
separate columns and includes a workbook sheet of reference differences and
two-decimal match flags.

For this task the user explicitly authorized matching MoE ShortAudio's saved
reference inputs for Japanese/Korean. Keep `replay/` and both manifests
immutable, and use the separately versioned CPU completion helper:

```bash
python plugins/phimm/scripts/short_audio_dtest/replay_moe_refs.py \
  --base-replay tmp/short_audio_dtest_2611s3a_20261208/replay \
  --historical-artifacts tmp/short_audio_dtest_2611s3a_20261208/historical_reference_search/discovered_shortaudio_metrics \
  --pack tmp/short_audio_dtest_2611s3a_20261208/scorer_moe_ref_v4 \
  --wfst-receipt tmp/short_audio_dtest_2611s3a_20261208/wfst_receipt.json \
  --output tmp/short_audio_dtest_2611s3a_20261208/replay_moe_ref_v4
```

The helper audits the terminal proof, historical TSV SHA, exact UUID sets,
pinned binary and ja/ko WFST hashes. It takes only the reference column from
the historical viv4 TSV; hypotheses always come from the saved S3A replay.
It reuses the ten verified WER results after artifact SHA checks and computes
only the missing two. These historical references equal Display text; they are
not recovered original lexical annotations. A new complete corpus score does
not establish agreement with the user table's unknown historical protocol.
Render the new `summary.json` with `report.py`, retaining the existing
`--ter-summary`, into a new report directory.

The current task's launch, transfer, header audit and monitoring receipts live
under `tmp/short_audio_dtest_2611s3a_20261208/`. No PR, commit or publication to
the upstream repository is part of this request.

## V4 step3291 without context

Use the current compact manifests with the merged export at
`az://orngwus2cresco/data/boren/outputs/v2611/remax_2611s3a_org_sc23_v4/global_step_3291/hf_export`.
Copy `catalog_compact.json` to a separate run directory and replace only its
`model` value. Preserve data paths, hashes and counts. Obtain the producer's
`export_receipt.json`; runtime preflight verifies every exported file's cached
SHA and all tensor shapes against that receipt instead of the step40 provenance.

Pass the same repeated `--override` values to preflight that will be used for
submission: `actor_rollout_ref.model.path=<V4 URI>`,
`trainer.experiment_name=<unique experiment>`, and
`asr.context_aware.enable=false`. Run `preflight.py --runtime --catalog
<run>/catalog.json --export-receipt <run>/export_receipt.json --output
<run>/runtime_preflight.json` after pool readiness, occupancy checks, source
sync, editable registration and complete audio prefetch. Submit only after
it passes, using `plugins/phimm/submit.py --evaluate --config-path
config/v2611_dev/eval --config-name eval_short_audio` with the exact overrides
and a unique `--submission-id`. Check that ID before retrying an unknown submission.

After native success and complete combined/per-dataset UUID and reference
verification, both `replay.py` and `ter_replay.py` accept `--catalog
<run>/catalog.json --submission-id <exact ID>` in addition to `--details`,
`--terminal-proof` and `--output`. Use the pinned CPU resources described above.
The selected catalog contains the authorized ja/ko references; those sets
are scored without altering the original v1 annotations.

Compare with the **measured** S3A `replay_moe_ref_v4/summary.json` (12-set WER
mean 8.8820161%), rather than the historical reference column:

```bash
python plugins/phimm/scripts/short_audio_dtest/compare.py \
  --baseline <baseline-run>/replay_moe_ref_v4/summary.json \
  --candidate <run>/replay/summary.json --state <run>/state.json \
  --output <run>/report
```

The state must identify `model_uri`, `submission_id` and `phase`. Omit
`--candidate` for Pending reports. The JSON/Excel preserve full-precision
WER/DTER, integer counts, source hashes and reference protocol; the PDF and
table images show two-decimal rates. Zero-baseline RER is undefined. Persist
GPU artifacts and release the exact owned pool before CPU scoring/reporting.
The original V4 task was stopped before submission; its local paths and paused
pool are handoff evidence, not completed evaluation results.
