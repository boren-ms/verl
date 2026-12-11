#!/bin/bash
# P3v3 PX evaluation on the pod: M3b-prefix decoding (Ray job, 8 GPUs) + M2 CAM++ linking (session_merge --out-m2).
# usage: p3v3_eval.sh RUN_PREFIX MODEL_DIR SEEDS [DATASETS]
#   RUN_PREFIX  e.g. lrl-rmain-s300  -> runs <RUN_PREFIX>-px-r<seed>
#   MODEL_DIR   HF dir (base: /root/data/bmc/models/moss-10304d92, or an rl_export output)
#   SEEDS       comma list of SHARD_SEED values, one decode each (e.g. 1,2)
# Outputs: /root/data/mwin/results/<run>/<ds>/w*/ (synced to Blob by run_node.py) and
#          /root/data/lrl/link-m2/<run>/<ds>/speaker_map.thr0.4.json (synced to Blob below).
set -u
PREFIX=$1 MODEL=$2 SEEDS=$3
DS=${4:-davidai-test,aishell4-test,alimeeting-test,ami-ihm,ami-sdm,ami-dev}
X=/root/code/verl/plugins/vibevoice_asr/experiments/diar_grpo_mwin
CAMPP=/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin
L=/root/data/lrl/link-m2
LOG=/root/data/lrl/eval_$PREFIX.log
cd /root/code/verl
echo "GIT $(git rev-parse HEAD) MODEL $MODEL" | tee -a $LOG
for seed in ${SEEDS//,/ }; do
  rid=$PREFIX-px-r$seed
  echo "SUBMIT $rid $(date -u +%H:%M:%S)" | tee -a $LOG
  MOSS_MODEL=$MODEL SHARD_SEED=$seed python $X/submit.py $rid m3b $DS --campplus $CAMPP >> $LOG 2>&1
  until ray job status $rid 2>&1 | grep -q -i -E "succeeded|failed|stopped"; do sleep 20; done
  echo "END $rid $(ray job status $rid 2>&1 | tail -1) $(date -u +%H:%M:%S)" | tee -a $LOG
done
export PYTHONPATH=/root/code/verl/plugins/vibevoice_asr/src
gpu=0
for seed in ${SEEDS//,/ }; do
  rid=$PREFIX-px-r$seed
  for ds in ${DS//,/ }; do
    (CUDA_VISIBLE_DEVICES=$((gpu % 8)) python -m vibevoice_asr.moss.session_merge "/root/data/mwin/results/$rid/$ds/w*/details.raw.jsonl" \
       --campplus $CAMPP --out-m2 $L/$rid/$ds --thresholds 0.4 >> /root/data/lrl/link_$rid.log 2>&1
     echo "LINKED $rid $ds rc=$?" >> $LOG) &
    gpu=$((gpu + 1))
  done
done
wait
bbb sync $L/ $B/p3v3/link-m2/ > /dev/null 2>&1
echo "EVAL_DONE $PREFIX $(date -u +%H:%M:%S)" | tee -a $LOG
