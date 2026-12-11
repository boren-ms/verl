#!/bin/bash
# P3v3: collect a global_step_N checkpoint whose FSDP shards live on several pods' local disks
# (through Blob), then export it as a merged MOSS HF directory on pod 0.
# usage (local machine): p3v3_export_ckpt.sh POOL RUN_ID STEP [NPODS]
set -euo pipefail
POOL=$1 RUN=$2 STEP=$3 NPODS=${4:-2}
C="picker brix ssh -c prod-westus2-cw-6 -n boren"
B=az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/p3v3/ckpt/$RUN/global_step_$STEP
L=/root/data/lrl/ckpt/$RUN/global_step_$STEP
for i in $(seq 0 $((NPODS - 1))); do
  $C $POOL-$i -- "bash -lc 'bbb sync $L/ $B/ > /dev/null 2>&1 && echo UP_$i'" &
done
wait
$C $POOL-0 -- "bash -lc 'set -o pipefail; bbb sync $B/ $L/ > /dev/null 2>&1; ls $L/actor | grep -c model_world_size; \
  cd /root/code/verl && PYTHONPATH=/root/code/verl:/root/code/verl/plugins/vibevoice_asr/src \
  python -m vibevoice_asr.moss.rl_export $L /root/data/bmc/models/moss-10304d92 /root/data/lrl/export/$RUN-s$STEP > /root/data/lrl/export_$RUN-s$STEP.log 2>&1 && tail -1 /root/data/lrl/export_$RUN-s$STEP.log && \
  bbb sync /root/data/lrl/export/$RUN-s$STEP/ az://orngwus2cresco/data/boren/data/verl/vibevoice_asr/diar-grpo-mwin/p3v3/export/$RUN-s$STEP/ > /dev/null 2>&1 && echo EXPORTED'"
