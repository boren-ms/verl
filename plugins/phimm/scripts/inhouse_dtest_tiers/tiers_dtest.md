# Four-tier Step40 baseline evaluation

`reference_ter.tsv` and `reference_eer.tsv` are the supplied **2611-stage3-v2**
tables, including their original per-locale averages. `catalog.json` resolves
every row to `~/code/MoE/scripts/audio_eval/manifests/2611_asr_eval_batches.tsv`.
Do not use the historical Step20 output as this baseline.

| Tier | TER datasets | EER datasets | Unique decodes | GPU topology |
| --- | ---: | ---: | ---: | --- |
| Tier1 | 45 | 44 | 73 | 2 nodes × 8 GPUs |
| Tier2 | 48 | 48 | 80 | 2 nodes × 8 GPUs |
| Tier3 | 59 | 22 | 65 | 2 nodes × 8 GPUs |
| Tier4 | 58 | 3 | 58 | 2 nodes × 8 GPUs |

The presets are `v2611_dev/eval/eval_tier{1,2,3,4}_dtest.yaml`; corresponding
data lists are `data/val_data/inhouse/tier{1,2,3,4}_dtest.yaml`. Shared TER/EER
datasets decode once. Every scorer receives an explicit source-row locale.
Source folder/report locales can differ from the actual row locale (for
example, ar-SA's Dictation rows use ar-BH). The established TER alias ha-NE →
ha-NG follows MoE's `run_SI_local.py`. Report labels remain those supplied.

The model is exactly the preset's Step40 `40_merged/qwen_hf/`, with adapters
and context disabled, greedy Display prompting, and one explicit language hint.
The constant prompt field prevents multi-word language names from being
interpreted as several code-switch languages by generic task preprocessing.
Scoring uses full original **DisplayTranscription** references, fixed
thread-local disfluencytolerant TER **2.22.1**, and strict nondisfluency
SpeechInsight EER **2.28.4** only for the listed EER suite members.

## Preparation

Run with the repository's Python environment (`uv run`):

```bash
python plugins/phimm/scripts/inhouse_dtest_tiers/generate.py --moe-root /home/boren/code/MoE
python plugins/phimm/scripts/inhouse_dtest_tiers/prepare.py --cache-dir <run-root>/prepared --publish
python plugins/phimm/scripts/inhouse_dtest_tiers/generate.py --inventory <run-root>/prepared/inventory.json
```

Preparation compares every original parent ID and both original references to
the existing clip records, retains exact clip selectors and `seg_index` order,
and checks each duration ≤60s. Existing overlap and nonmonotonic starts are
preserved and counted, never silently repaired. Each derived parent manifest is
immutable: existing different bytes are refused, published bytes are read back
and SHA256-checked. Missing/invalid datasets block readiness, never shrink suites.
Original and segmented source bytes and their SHA256 are retained in the cache.

Some selected datasets have no Orange original manifest or pre-existing clip
manifest. Their exact Corp source is resolved from MoE's 2611 AMLT configuration
(`highperf01safn/data/users/ruchaofan/Evaluation/InhouseASR_2605`). The run's
`transfer_sources.py` copies only the 276 selected dataset prefixes through
`orngtransfer`, without overwriting existing Orange files. It separately saves
the original `test.jsonl` and `txflow_id.txt` snapshots under the case-owned
source-audit root. `audit_sources.py` requires the MoE TxFlow identity, exact
parent IDs, both references, row locales and audio basenames. It records actual
source byte count and SHA256. MoE's `estimated_jsonl_bytes` is an estimate,
not an immutable version identifier. Explicit reference revisions additionally
pin the fresh Corp snapshot SHA256. Path rewriting or JSON formatting can
explain byte differences; changed references cannot.

When a reference update is authorized, preserve old files and receipts and
publish a new owned revision. Update both the parent reference and clip metadata
from the verified Corp snapshot, preserving all audio selectors, segment bounds
and ordering. Bind the new explicit reference URI into normalized parents; cache
reuse must match both reference and clip-manifest URIs. Record the original and
new hashes and rerun the full Tier source audit before launch. The supplied
reference scores do not establish which historical reference revision they used.

`build_missing_segments.py` runs MoE's Smart VAD only where an existing clip
manifest is absent. It retains original references and audio, records source
audio hashes, model/code hashes and all generated boundaries, and publishes to
a new owned segment root. General audio uses 30-second chunks and entity sets
40-second chunks. Existing clips are never regenerated. New boundaries are
**not established as identical to the historical reference decoding**; this is
an explicit limitation of numerical parity. A failed operation requires
diagnosis before another attempt.

The run's locked `drive_preparation.py` waits for the already-running transfer
and initial preparation processes, binds generated segments, finishes missing
preparation, audits all sources, refreshes the request, and invokes the parallel
launcher. Do not start duplicate preparation, transfer, pool or submission
requests. Do not rerun `generate.py --moe-root` after binding derived source
overrides; use `--inventory` on the existing catalog instead.

A complete Tier does not wait for the other Tiers: run `audit_sources.py
--run-root <root> --tier Tier1`, then the run-root `refresh_request.py --tier
Tier1`. `generate.py --inventory <inventory> --tier Tier1` validates and binds
only that Tier and writes only its presets. Other Tiers retain their existing
catalog entries. The launcher admits each individually `data_ready` case;
all source, published hash, reference and production preflight checks still
apply to every dataset in that case. The live run's `advance_ready_tiers.py`
coordinates this path with the existing builder, without a second preparation
or copy job. Use its lock and exact coordinator identity checks before shared
state changes. A failed Tier cannot block independent verified Tiers.

After preparation, generation binds the **actual source-row scoring locale**,
published manifest SHA256 and exact parent/segment counts into the catalog.
Without this binding, `preflight.py` refuses evaluation. The preflight composes
the real Hydra preset, exercises the production dataset loader and model asset
loaders, checks every source prompt/reference/clip/count, opens one clip per
dataset and runs the fixed scorers for every selected scoring locale. Both GPU
nodes additionally need fresh occupancy, image and source snapshot audits.

## Comparison

Each dataset rate is computed from its summed parent error/reference counts.
Each official **average** is the arithmetic mean of the exact selected dataset
rates within that **Tier + locale + metric suite**. Never average only completed
datasets, pool token/entity counts into an average row, or include TER-only
datasets in an EER average. Preserve the supplied average directly as the
reference; record any difference from the mean of its rounded component rows.

Comparison columns: reference %, our decoded %, `ours − reference` percentage
points, and `(reference − ours) / reference × 100` relative error reduction
(positive is better). Undefined reduction at a zero reference stays empty.
Retain raw counts, unrounded rates, source paths/hashes and native terminal
evidence. Reference values were supplied at two decimals; matched dataset names
alone do not establish identical upstream prompts, segmentation or hypotheses.

Runtime state and evidence for this request are under
`tmp/run_openasr_exp/inhouse_tiers_step40_20261203/`. Four independent case-owned
2×8 pools run in parallel when admitted. No training or other evaluations are
part of this request.
