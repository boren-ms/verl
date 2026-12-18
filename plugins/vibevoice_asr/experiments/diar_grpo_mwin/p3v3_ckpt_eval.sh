#!/bin/bash
# P3v3 checkpoint evaluation driver (local machine):
#   1. export global_step_STEP of p3v3-<TAG>-20261211-<REV> (gather shards via Blob, merge LoRA)  [training pool]
#   2. PX decoding x2 (SHARD_SEED 1,2) + M2 linking on the eval pool (serialized with flock)          [eval pool]
#   3. local scoring (score.py) of both runs on DATASETS
# SUF: run-ID suffix for extra decodes of an already-evaluated checkpoint (Ray submission IDs must be unique)
# usage: [SCORE_ONLY=1] [SKIP_EXPORT=1] [SUF=t] p3v3_ckpt_eval.sh TAG(rmain|rwin) STEP DATASETS [REV]
set -euo pipefail
TAG=$1 STEP=$2 DS=$3 REV=${4:-r3}
RUN=p3v3-$TAG-20261211-$REV
X=$(cd "$(dirname "$0")" && pwd)
EVAL_POD=vibevoice-paper-repro-n1-critical
C="picker brix ssh -c prod-westus2-cw-6 -n boren"
BL=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin
M=/home/boren/data/mwin
PREFIX=p3v3-$TAG-s$STEP${SUF:-}
if [ -z "${SCORE_ONLY:-}" ]; then
if [ -z "${SKIP_EXPORT:-}" ]; then  # SKIP_EXPORT: export already on Blob (training pool may be paused)
echo "EXPORT $RUN s$STEP $(date -u +%H:%M:%S)"
"$X/p3v3_export_ckpt.sh" p3v3-$TAG-n2-critical $RUN $STEP | tail -2
fi
echo "DECODE $PREFIX $(date -u +%H:%M:%S)"
$C $EVAL_POD -- "bash -lc 'bbb sync $BL/p3v3/export/$RUN-s$STEP/ /root/data/lrl/export/$RUN-s$STEP/ > /dev/null 2>&1; \
  flock /root/data/lrl/eval.lock bash /root/code/verl/plugins/vibevoice_asr/experiments/diar_grpo_mwin/p3v3_eval.sh \
  $PREFIX /root/data/lrl/export/$RUN-s$STEP 1,2 $DS 2>&1 | grep -E \"END|EVAL_DONE|LINKED.*rc=[1-9]\"'"
fi
echo "SCORE $PREFIX $(date -u +%H:%M:%S)"
mkdir -p $M/p3v3/logs
for s in 1 2; do  # only this checkpoint's runs (syncing all of link-m2 grows with every checkpoint)
  r=$PREFIX-px-r$s
  for ds in ${DS//,/ }; do
    timeout 1800 bbb sync $BL/results/$r/$ds/ $M/results/$r/$ds/ > /dev/null 2>&1 || echo "SYNC_FAIL results $r $ds"
    timeout 1800 bbb sync $BL/p3v3/link-m2/$r/$ds/ $M/p3v3/link-m2/$r/$ds/ > /dev/null 2>&1 || echo "SYNC_FAIL link $r $ds"
  done
done
cd "$X/../.."
pids=()
for s in 1 2; do
  r=$PREFIX-px-r$s
  for ds in ${DS//,/ }; do
    BMC=$M python3 experiments/base_model_compare/score.py p3v3-$r-thr0.4 $M/results/$r $ds --speaker-map-dir $M/p3v3/link-m2/$r \
      > $M/p3v3/logs/score_${r}_$ds.log 2>&1 &
    pids+=($!)
  done
done
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
echo "SCORED $PREFIX rc=$rc $(date -u +%H:%M:%S)"
