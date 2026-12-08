# v0: Earnings + Fisher with generated context

The single recipe is
[`remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256.yaml`](src/recipe/phimm/config/v2611_dev/earnings/prompt_ctx/remax_2611s3a_earnings_original_sc23_fisher_original_sc23_genh2_gspo_lr2p4e6_bs256.yaml).
It inherits verl's native `ppo_trainer` defaults. Its active data manifests,
sampling quotas and English reward definitions are included directly in the
YAML, replacing the source recipe's chain of historical experiment presets.
It is the default configuration for both entry points below.

## Configuration

| Setting | Value |
| --- | --- |
| Model | Qwen3.5-Audio 9B, 2611s3a merged SFT step 40; exact Azure path in the YAML |
| Training data | Earnings original + saved SC23 views, and Fisher original + saved SC23 views |
| Sampling | 266,555 rows from each source; 533,110 total |
| Hardware | 4 nodes × 8 GPUs |
| Algorithm | ReMax advantages, GSPO policy loss, 8 sampled trajectories per recording |
| Learning rate | Constant 2.4e-6 |
| Batch / updates | 256 recordings; 2,082 updates in one epoch, dropping 118 leftover rows |
| Adapter | LoRA rank 320, alpha 640; target modules specified in the YAML |
| Context | Generated text from the previous 2 segments, in training, greedy baselines and validation |
| Token limits | 4,096 prompt + 768 response; validation and greedy baseline response limit 512 |
| Validation | Earnings21, Earnings22 and CORAAL; every 200 updates |
| Checkpoints | Every 100 updates and at completion; keep 2 local actor checkpoints |

SC23 partitions and the one-second minimum/fallback policy are already
materialized in the two compressed training manifests. No online segmentation
or data-preparation step is needed. The manifests live under
`az://orngwus2cresco/data/boren/data/Training/earnings_whole_sc23_fisher_sc23_min1s_20261127_v1/`.
OpenLong validation uses the three `OpenASR_long_seg_presegment_30s` ZIP manifests
listed in `data.val_data`.

Each recording gets a shared greedy baseline and eight sampled trajectories.
Segments in a recording decode in order, with up to two previous generated
transcripts appended to the user prompt. Context resets for each recording.
The scorer joins segment text against the parent reference and assigns the
parent reward to its segment trajectories. Training rewards combine character,
word, deletion, insertion and keyword accuracy deltas from the greedy baseline,
plus absolute language/format scores. The YAML specifies the weights and clips;
the weighted sum is divided by 2. Validation reports English compound-aware WER
from summed error/reference counts and also saves keyword error counts.

## Install and inspect

Use Python 3.12 in a provisioned CUDA training environment. The imported audio
plugin originated with vLLM 0.24.0, PyTorch 2.11.0, Transformers 5.3.0 and
FlashAttention 2.8.3. Current main's newer GPU dependency pins require separate
GPU validation; local configuration and CPU tests do not establish that
compatibility. Install FFmpeg on `PATH` for audio resampling.

From the repository root, install the packages without replacing the GPU stack,
then install the small recipe dependencies:

```bash
uv pip install --no-deps -e . -e plugins/phimm -e plugins/qwen35_audio
uv pip install blobfile cachetools jiwer kaldialign regex soundfile

# Compose and resolve the complete configuration without loading the model.
python -m recipe.phimm.main_asr_remax --cfg job --resolve
```

The Hugging Face model and Azure datasets require working Blob authentication
on every node. The configured model directory must contain the checkpoint,
tokenizer and processor assets. `HF_HUB_OFFLINE=1` is set for workers, so those
assets must be complete. Override `actor_rollout_ref.model.path` to use a verified
local or alternative Azure checkpoint.

## Validate and launch

Run the preflight on the provisioned GPU environment before training. It loads
the actual manifests and processor, checks row/source budgets and schemas, and
compares Hugging Face and vLLM prompt tokenization on a sample from each source.

```bash
python -m recipe.phimm.preflight trainer.experiment_name=v0-preflight

# Install/sync the same checkout and packages on every node in the Ray pool.
RAY_ADDRESS=auto python -m recipe.phimm.main_asr_remax \
  trainer.experiment_name=v0-run-001
```

Set a unique experiment name for a fresh run. The defaults save local artifacts
to `$HOME/checkpoints/v2611/<experiment>` and upload checkpoints and validation
artifacts to `az://orngwus2cresco/data/boren/outputs/v2611/<experiment>`.
`resume_mode=auto` resumes a committed remote checkpoint when one exists.
Validation outputs include per-dataset JSONL and `<step>.metrics.json` under
`val_data_gen`. The entry point writes `effective_config.yaml` locally.

For validation only, use the same entry point with `trainer.val_only=true` and
a separate experiment name. To change the batch size or training data, update
`asr.expected_training_rows`, `asr.expected_training_steps` and
`trainer.total_training_steps` consistently; the runtime checks these budgets.

## Local checks

```bash
PYTHONPATH=plugins/phimm/src:. python -m pytest -q plugins/phimm/tests
```

These tests cover generated-context history, reward alignment, the v0 data
budget, live interpolations, shared greedy-baseline rewards and parent-level
validation counts. GPU preflight and distributed training are separate checks.
