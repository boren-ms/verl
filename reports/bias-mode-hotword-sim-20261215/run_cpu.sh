#!/usr/bin/env bash
set -euo pipefail
cd /tmp/bias-mode-hotword-sim-20261215
export PYTHONPATH=/tmp/dynamic-hotword-rules-v2-20261215/deps:/tmp/hotword-route-20261215/deps:/root/code/verl/plugins/phimm/src
export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data
export DOTNET_ROOT=/tmp/eer-history-keyword-oracle-20261215/pack/dotnet
export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
nice -n 19 ionice -c 3 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python test_bias.py > tests.log 2>&1
for suite in eer openlong; do
    nice -n 19 ionice -c 3 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python bias_sim.py --suite "$suite" > "$suite-run.log" 2>&1
done
for script in audit_runtime.py audit_results.py; do
    nice -n 19 ionice -c 3 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python "$script" > "${script%.py}.log" 2>&1
done
