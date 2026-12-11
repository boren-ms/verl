#!/bin/bash -l
# P3v3 full run on a 2x8 pool (run on pod 0 after p3v3_train_setup.sh on every pod and the Ray join).
# usage: p3v3_train.sh main|win RUN_ID [extra hydra overrides]
set -euo pipefail
MODE=$1 ID=$2; shift 2
cd /root/code/verl
export MOSS_RL_MODEL=/root/data/bmc/models/moss-10304d92
export MOSS_RL_DATA=/root/data/lrl/traj/p3v3_train.jsonl
export MOSS_RL_CAMPPLUS=/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt
export PYTHONPATH=/root/data/bmc/MOSS-Transcribe-Diarize
sha256sum $MOSS_RL_DATA
python plugins/phimm/submit.py --submission-id $ID --config-path config/v2611_dev/moss --config-name linked_rl_$MODE \
  trainer.default_local_dir=/root/data/lrl/ckpt/$ID "$@"
