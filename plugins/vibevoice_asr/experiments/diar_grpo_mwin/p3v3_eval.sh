#!/bin/bash
# P3v3 evaluation on the pod (same recipes as P3-E0d):
#   KIND=px      M3b-prefix decoding (Ray job, 8 GPUs) + M2 CAM++ linking (session_merge --out-m2)   [default]
#   KIND=m2vllm  M1 decoding + M2 CAM++ linking (speaker_link); M2_DECODE_ARGS sets the window length
# usage: [KIND=px|m2vllm] p3v3_eval.sh RUN_PREFIX MODEL_DIR SEEDS [DATASETS]
#   RUN_PREFIX  e.g. p3v3-rmain-s300  -> runs <RUN_PREFIX>-<kind>-r<seed>
#   MODEL_DIR   HF dir (base: /root/data/bmc/models/moss-10304d92, or an rl_export output)
#   SEEDS       comma list of SHARD_SEED values, one decode each (e.g. 1,2)
# Outputs: /root/data/mwin/results/<run>/<ds>/w*/ (synced to Blob by run_node.py) and
#          /root/data/lrl/link-m2/<run>/<ds>/speaker_map.thr0.4.json (synced to Blob .../p3v3/link-m2/).
set -u
PREFIX=$1 MODEL=$2 SEEDS=$3
DS=${4:-davidai-test,aishell4-test,alimeeting-test,ami-ihm,ami-sdm,ami-dev}
KIND=${KIND:-px}
X=/root/code/verl/plugins/vibevoice_asr/experiments/diar_grpo_mwin
CAMPP=/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin
L=/root/data/lrl/link-m2
LOG=/root/data/lrl/eval_$PREFIX-$KIND.log
case $KIND in
  px) MODE=m3b; EXTRA=(--campplus $CAMPP) ;;
  # M2_DECODE_ARGS: extra window_decode args, e.g. "--window-seconds 600 --min-tail-seconds 300" (with
  # MOSS_TD_MAX_AUDIO_S=960 in the environment for windows up to 900 s).
  m2vllm) MODE=m1; read -r -a EXTRA <<< "${M2_DECODE_ARGS:-}" ;;
  *) echo "unknown KIND $KIND"; exit 2 ;;
esac
cd /root/code/verl
echo "GIT $(git rev-parse HEAD) MODEL $MODEL KIND $KIND DS $DS EXTRA ${EXTRA[*]:-}" | tee -a $LOG
for seed in ${SEEDS//,/ }; do
  rid=$PREFIX-$KIND-r$seed
  echo "SUBMIT $rid $(date -u +%H:%M:%S)" | tee -a $LOG
  if ! MOSS_MODEL=$MODEL SHARD_SEED=$seed python $X/submit.py $rid $MODE $DS "${EXTRA[@]}" >> $LOG 2>&1; then
    echo "SUBMIT_FAIL $rid (see $LOG)" | tee -a $LOG; exit 1
  fi
  until ray job status $rid 2>&1 | grep -q -i -E "succeeded|failed|stopped"; do sleep 20; done  # status is on stderr
  echo "END $rid $(ray job status $rid 2>&1 | tail -1) $(date -u +%H:%M:%S)" | tee -a $LOG
done
export PYTHONPATH=/root/code/verl/plugins/vibevoice_asr/src
gpu=0
for seed in ${SEEDS//,/ }; do
  rid=$PREFIX-$KIND-r$seed
  for ds in ${DS//,/ }; do
    raw="/root/data/mwin/results/$rid/$ds/w*/details.raw.jsonl"
    (if [ $KIND = px ]; then
       CUDA_VISIBLE_DEVICES=$((gpu % 8)) python -m vibevoice_asr.moss.session_merge "$raw" \
         --campplus $CAMPP --out-m2 $L/$rid/$ds --thresholds 0.4 >> /root/data/lrl/link_$rid.log 2>&1
     else
       CUDA_VISIBLE_DEVICES=$((gpu % 8)) python -m vibevoice_asr.moss.speaker_link "$raw" $L/$rid/$ds \
         --campplus $CAMPP --thresholds 0.4 >> /root/data/lrl/link_$rid.log 2>&1
     fi
     echo "LINKED $rid $ds rc=$?" >> $LOG) &
    gpu=$((gpu + 1))
  done
done
wait
bbb sync $L/ $B/p3v3/link-m2/ > /dev/null 2>&1
echo "EVAL_DONE $PREFIX $KIND $(date -u +%H:%M:%S)" | tee -a $LOG
