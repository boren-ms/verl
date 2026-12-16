#!/usr/bin/env bash
set -euo pipefail
cd /tmp/bias-hotword-highprec-20261216
CODE_ROOT="${HIGHPREC_CODE_ROOT:-/tmp/bias-highprec-word-code}"
export PYTHONPATH=/tmp/dynamic-hotword-rules-v2-20261215/deps:/tmp/hotword-route-20261215/deps:${CODE_ROOT}/plugins/phimm/src
export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data
export DOTNET_ROOT=/tmp/eer-history-keyword-oracle-20261215/pack/dotnet
export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
export PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python -m unittest -v test_filters > unit-tests.log 2>&1
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python -m pytest -q --noconftest "${CODE_ROOT}/plugins/phimm/tests/test_hotword_rules.py" > production-tests.log 2>&1
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python analyze.py
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python analyze_plus.py
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python analyze_word.py
nice -n 19 ionice -c 3 taskset -c 121 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python audit_budget.py
tar -czf evidence.tar.gz summary.json retrieval-88.json history-cases-73.json missing-25.json segments.json.gz event-flags.json.gz unit-tests.log production-tests.log plus-summary.json plus-events.json.gz plus-segments.json.gz word-summary.json word-events.json.gz word-segments.json.gz
nice -n 19 ionice -c 3 bbb cp evidence.tar.gz az://orngwus2cresco/data/boren/outputs/v2611_eval/bias-hotword-highprec-20261216/evidence.tar.gz
