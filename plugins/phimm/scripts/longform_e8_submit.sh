#!/usr/bin/env bash
set -euo pipefail
cd /root/code/verl
seconds=${1:?window seconds required}
suffix=${2:-}
case "$seconds" in 90|120|180) ;; *) exit 2 ;; esac
mkdir -p /root/longform/r4
uv pip install --system --no-deps --no-build-isolation -e . -e plugins/phimm -e plugins/qwen35_audio > /root/longform/r4/register.log 2>&1
git rev-parse HEAD
python -c "import verl.audio_source, recipe.phimm; print(verl.audio_source.__file__)"
ray job list 2>/dev/null
python plugins/phimm/submit.py --submission-id "longform-v2d-eurs-s1400-e8-h0-merge${seconds}s${suffix}" \
  --evaluate --config-name "eval_longform_v2d_eurs_h0_merge${seconds}s_zip" \
  --config-path config/v2611_dev/eval \
  "trainer.experiment_name=longform-v2d-eurs-s1400-e8-h0-merge${seconds}s" \
  actor_rollout_ref.model.path=az://orngwus2cresco/data/boren/outputs/v2611/longform_asr/v2d_eurs_step1400_hf \
  actor_rollout_ref.model.lora_rank=0 trainer.resume_mode=disable trainer.nnodes=1 trainer.n_gpus_per_node=8 \
  "trainer.logger=[console]"
