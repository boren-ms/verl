# Paired EUR reference-format comparison

Both recipes start from the same fresh V2D seed checkpoint and use the same
1,161 changed records, including original audio and SC23 audio variants.
Only the selected training reference version and experiment/output names differ.

| Version | Training recipe | DataSpec |
| --- | --- | --- |
| Original `EUR 65 million` | `remax_2611s3a_eur_changed_original.yaml` | `data/train_data/offline_audio/eur_changed/eur_changed_original_v1.yaml` |
| Updated `65 million euros` | `remax_2611s3a_eur_changed_euros.yaml` | `data/train_data/offline_audio/eur_changed/eur_changed_euros_v1.yaml` |

The shared recipe is `eur_changed_base.yaml`. DataSpecs preserve source names,
order, audio selectors, language prompts and non-text metadata. There are 397
Earnings original, 394 Earnings SC23, 185 Quartr Batch2 original and 185 Quartr
Batch2 SC23 records. These contain 1,712 rewritten amount spans per version.
Org and SC23 can share source audio; they are retained as requested variants,
not claimed as 1,161 independent recordings.

Published manifests and SHA-256 provenance:
`az://orngwus2cresco/data/boren/data/Training/v2d_eur_changed_only_v1/`.
Each version has four JSONLs in `original/` or `euros/`. `membership.jsonl`
records exact original source row indices. `summary.json` records counts,
durations, source hashes and published-manifest hashes. The local reproducible
build and verification files live at
`/home/boren/data/Training/v2d_eur_changed_only_v1/`.

Training retains V2D's identity reward, GSPO/ReMax, LoRA rank 320 / alpha 640,
learning rate 2.4e-6, generated text history 2 and seed. Both recipes use batch
64 on 1 node × 8 GPUs. The budget is 1 epoch, 72 optimizer steps. Each source's
`data.mix` sample budget is four times its manifest row count: 1,588 / 1,576 /
740 / 740, for 4,644 mixed rows from 1,161 source records. Native `drop_last`
uses 72 full batches (4,608 processed row presentations) and omits the final
36 mixed rows. The paired versions use the same membership and sampler settings.
Resume is disabled. Validate before training (step 0), then at steps 36 and 72 (`test_freq: 36`).
Checkpoint cadence is `save_freq: 100`; the trainer also saves at the final
step 72, so there is no intermediate periodic checkpoint in this 72-step run.

Validation uses **standard full Earnings22 long-form**, with 125 grouped parent
recordings and 17,099 presegmented clips, via
`data/val_data/openasr/earnings22_long_verb_langhint_zip.yaml`. Parent references,
ZIP audio selectors, generated history and canonical OpenASR English scoring
are preserved. This is the existing test corpus, reused as requested for this
formatting comparison; it is not an untouched final holdout. Other V2D validation
corpora are outside this comparison's configured validation scope.

CPU verification uses complete sampled validation JSONLs cached byte-for-byte
with the same native reader; only the verification process substitutes local
manifest paths. The actual training recipes retain all canonical cloud paths.
`validation_source_versions.json` pins all 28 cloud object versions;
`validation_cache_manifest.json` records sampled shard versions and local SHA-256
hashes. `verification.json` reports the checked segment/parent/shard counts;
this smoke check does not claim a fresh full 125-parent validation loader pass.
Audio paths inside those manifests retain their cloud ZIP ranges.

Completed CPU checks: 1,161 underlying records per version, mixed four times
into 4,644 rows in each native training reader; paired sampled
audio order; four training sources with all 1/1/2/3 selected audio segments
decoded; validation reader smoke coverage of 2 shards, 10 parent groups and
932 segments; one validation ZIP-backed segment decoded; actual identity
reward calls for exact text, changed currency format, a substitution and empty
output; canonical validation scorer exact-match call. The original source
hashes and all selected raw non-text fields were checked before publication.
See local `verification.json`, `verification.log`, `verification_rewards.log`,
`effective_diff_pair.json` and `effective_diff_parent.json` for evidence. Model
and optimizer hyperparameters match V2D, with the requested batch size of 64.
The parent diff records the data/validation scope, batch, topology, budget,
cadence and fresh output identities.

Resolve either config through the actual training entrypoint:

```bash
PYTHONPATH=plugins/phimm/src .venv/bin/python -m recipe.phimm.main_asr_remax \
  --config-path config/v2611_dev/earnings \
  --config-name prompt_ctx/remax_2611s3a_eur_changed_original \
  --cfg job --resolve

PYTHONPATH=plugins/phimm/src .venv/bin/python -m recipe.phimm.main_asr_remax \
  --config-path config/v2611_dev/earnings \
  --config-name prompt_ctx/remax_2611s3a_eur_changed_euros \
  --cfg job --resolve
```

These commands only print configs. No training jobs are submitted by this change.
Before a future launch, run the model/processor preflight on the allocated
training workers to verify expanded audio token lengths, runtime dependencies
and generated-history limits. CPU reader/audio/scorer checks do not replace
that GPU-environment preflight. Existing scheduled V2D jobs are unchanged.
