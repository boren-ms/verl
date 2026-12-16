#!/usr/bin/env bash
set -euo pipefail
CODE_ROOT="${R6W_CODE_ROOT:-/tmp/bias-r6w-implementation-code}"
RESULT_ROOT="${R6W_RESULT_ROOT:-/tmp/bias-r6w-implementation-20261216}"
mkdir -p "$RESULT_ROOT"
cd "$CODE_ROOT"
export PYTHONPATH="/tmp/dynamic-hotword-rules-v2-20261215/deps:/tmp/hotword-route-20261215/deps:$CODE_ROOT/plugins/phimm/src:$CODE_ROOT"
export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES= PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
export HOTWORD_R6W_FROZEN_ROOT=/tmp
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  -m pytest plugins/phimm/tests/test_hotword_rules.py plugins/phimm/tests/test_agent_loop.py \
  plugins/phimm/tests/test_context_prompt.py plugins/phimm/tests/test_bias_eval_configs.py \
  plugins/phimm/tests/test_prompts.py -q --tb=short 2>&1 | tee "$RESULT_ROOT/tests.log"
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  reports/bias-mode-hotword-sim-20261215/dependency_preflight.py > "$RESULT_ROOT/dependency-preflight.json"
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python \
  reports/bias-r6w-implementation-20261216/render_example.py > "$RESULT_ROOT/render-example.log"
