#!/bin/bash
# P3-E0d pod chain: four decodes (Ray jobs, 8 GPUs each, one after another), then the M2 association
# (CAM++ on GPU, one process per GPU). Run on the pod with nohup; logs in /root/data/mwin/e0d/.
#   A  mwin-moss-m1-vllm-20261210-r2       M1 rerun (SHARD_SEED=2)        -> speaker_link (M2-vLLM recipe)
#   B  mwin-moss-m3b-vllm-20261210-r2      M3b rerun (SHARD_SEED=2)       -> session_merge --out-m2 (M2-on-M3b)
#   C  mwin-moss-m3bsil-vllm-20261210-r1   silence prefix (M3b r1 layout) -> session_merge --out-m2
#   D  mwin-moss-m3bfor-vllm-20261210-r1   foreign-speech prefix          -> session_merge --out-m2
# Also recomputed on GPU as consistency checks: speaker_link on M1 r1, session_merge --out-m2 on M3b r1.
set -u
E=/root/data/mwin/e0d
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin
X=/root/code/verl/plugins/vibevoice_asr/experiments/diar_grpo_mwin
CAMPP=/root/data/bmc/models/campplus-zh-en/campplus_cn_en_common.pt
DS=davidai-test,aishell4-test,alimeeting-test,ami-ihm,ami-sdm
mkdir -p $E
cd /root/code/verl
echo "GIT $(git rev-parse HEAD)" | tee -a $E/chain.log

run() {  # RUN_ID MODE [SHARD_SEED] -- extra args
  local rid=$1 mode=$2 seed=$3; shift 3
  echo "SUBMIT $rid $(date -u +%H:%M:%S)" | tee -a $E/chain.log
  SHARD_SEED=$seed python $X/submit.py $rid $mode $DS "$@" >> $E/chain.log 2>&1
  until ray job status $rid 2>&1 | grep -q -i -E "succeeded|failed|stopped"; do sleep 20; done  # status is on stderr
  echo "END $rid $(ray job status $rid 2>&1 | tail -1) $(date -u +%H:%M:%S)" | tee -a $E/chain.log
}

# SKIP_A=1: A already finished (first launch missed the job end, see the P3-E0d report)
[ -z "${SKIP_A:-}" ] && run mwin-moss-m1-vllm-20261210-r2 m1 2
run mwin-moss-m3b-vllm-20261210-r2 m3b 2 --campplus $CAMPP
run mwin-moss-m3bsil-vllm-20261210-r1 m3b-silence "" --prefix-plan $E/plans/{ds}.json
run mwin-moss-m3bfor-vllm-20261210-r1 m3b-foreign "" --prefix-plan $E/plans/{ds}.json

# M3b r1 raw outputs (for the GPU recompute of M2-on-M3b r1)
bbb sync $B/results/mwin-moss-m3b-vllm-20261210-r1/ /root/data/mwin/results/mwin-moss-m3b-vllm-20261210-r1/ > /dev/null 2>&1
bbb sync $B/results/mwin-moss-m1-vllm-20261210-r1/ /root/data/mwin/results/mwin-moss-m1-vllm-20261210-r1/ > /dev/null 2>&1

echo "LINK_START $(date -u +%H:%M:%S)" | tee -a $E/chain.log
export PYTHONPATH=/root/code/verl/plugins/vibevoice_asr/src
gpu=0
for spec in m1:mwin-moss-m1-vllm-20261210-r1 m1:mwin-moss-m1-vllm-20261210-r2 \
            m2:mwin-moss-m3b-vllm-20261210-r1 m2:mwin-moss-m3b-vllm-20261210-r2 \
            m2:mwin-moss-m3bsil-vllm-20261210-r1 m2:mwin-moss-m3bfor-vllm-20261210-r1; do
  kind=${spec%%:*}; rid=${spec#*:}
  (
    for ds in ${DS//,/ }; do
      raw="/root/data/mwin/results/$rid/$ds/w*/details.raw.jsonl"
      if [ $kind = m1 ]; then
        CUDA_VISIBLE_DEVICES=$gpu python -m vibevoice_asr.moss.speaker_link "$raw" $E/link-m2/$rid/$ds --campplus $CAMPP \
          --thresholds 0.4 >> $E/link_$rid.log 2>&1
      else
        CUDA_VISIBLE_DEVICES=$gpu python -m vibevoice_asr.moss.session_merge "$raw" --campplus $CAMPP \
          --out-m2 $E/link-m2/$rid/$ds --thresholds 0.4 >> $E/link_$rid.log 2>&1
      fi
      echo "LINKED $rid $ds rc=$?" >> $E/chain.log
    done
  ) &
  gpu=$((gpu + 1))
done
wait
echo "LINK_DONE $(date -u +%H:%M:%S)" | tee -a $E/chain.log
bbb sync $E/ $B/e0d/ > /dev/null 2>&1
echo "CHAIN_DONE $(date -u +%H:%M:%S)" | tee -a $E/chain.log
