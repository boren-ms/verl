#!/bin/bash
# P3-E0d local part: sync the pod outputs from Blob, score every system (CPU), run the analysis.
set -e
M=/home/boren/data/mwin
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin
DS=davidai-test,aishell4-test,alimeeting-test,ami-ihm,ami-sdm
OUT=${1:-$M/e0d/tables}
cd $M/results
for r in mwin-moss-m1-vllm-20261210-r2 mwin-moss-m3b-vllm-20261210-r2 mwin-moss-m3bsil-vllm-20261210-r1 mwin-moss-m3bfor-vllm-20261210-r1; do
  timeout 900 bbb sync $B/results/$r/ $r/ > /dev/null 2>&1
done
timeout 900 bbb sync $B/e0d/ $M/e0d/pod/ > /dev/null 2>&1
L=$M/e0d/pod/link-m2
cd /home/boren/orca/workspaces/verl/glaucus/plugins/vibevoice_asr
mkdir -p $M/e0d/logs
for spec in m2vllm-r1:mwin-moss-m1-vllm-20261210-r1 m2vllm-r2:mwin-moss-m1-vllm-20261210-r2 \
            m2onm3b-r1:mwin-moss-m3b-vllm-20261210-r1 m2onm3b-r2:mwin-moss-m3b-vllm-20261210-r2 \
            c-m2:mwin-moss-m3bsil-vllm-20261210-r1 d-m2:mwin-moss-m3bfor-vllm-20261210-r1; do
  sys=e0d-${spec%%:*}-thr0.4; rid=${spec#*:}
  for ds in ${DS//,/ }; do
    BMC=$M python3 experiments/base_model_compare/score.py $sys $M/results/$rid $ds --speaker-map-dir $L/$rid > $M/e0d/logs/score_${sys}_$ds.log 2>&1 &
  done
done
wait
tail -qn1 $M/e0d/logs/score_*.log | cut -c1-120
VV=/home/boren/orca/workspaces/verl/vibevoice-paper-repro/tmp/vvrepro
cd experiments/diar_grpo_mwin && $VV/scoring/.venv/bin/python e0d_analyze.py $OUT
