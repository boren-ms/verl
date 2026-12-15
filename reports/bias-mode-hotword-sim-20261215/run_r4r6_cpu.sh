#!/usr/bin/env bash
set -euo pipefail
cd /tmp/bias-mode-hotword-sim-20261215
export PYTHONPATH=/tmp/dynamic-hotword-rules-v2-20261215/deps:/tmp/hotword-route-20261215/deps:/tmp/bias-r4r6-code/plugins/phimm/src
export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data
export DOTNET_ROOT=/tmp/eer-history-keyword-oracle-20261215/pack/dotnet
export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
nice -n 19 ionice -c 3 taskset -c 120,121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  simulate_r4r6.py --suite eer --jobs 2 > eer-r4r6-run.log 2>&1
if [[ -f /tmp/eer-r4r6-golden.json ]]; then
  nice -n 19 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
    compare_sim_summaries.py /tmp/eer-r4r6-golden.json eer-r4r6-summary.json > r4r6-optimization-parity.json
fi
nice -n 19 ionice -c 3 taskset -c 120,121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  simulate_r4r6.py --suite openlong --jobs 2 > openlong-r4r6-run.log 2>&1
nice -n 19 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  audit_r4r6.py > r4r6-validation.log 2>&1
