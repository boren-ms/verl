#!/usr/bin/env bash
set -euo pipefail
cd /tmp/bias-hotword-diagnosis-20261216
export PYTHONPATH=/tmp/dynamic-hotword-rules-v2-20261215/deps:/tmp/hotword-route-20261215/deps:/tmp/bias-r4r6-code/plugins/phimm/src
export NLTK_DATA=/tmp/dynamic-hotword-rules-v2-20261215/nltk_data
export DOTNET_ROOT=/tmp/eer-history-keyword-oracle-20261215/pack/dotnet
export DOTNET_PROCESSOR_COUNT=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false CUDA_VISIBLE_DEVICES=
nice -n 19 ionice -c 3 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python diagnose.py
nice -n 19 ionice -c 3 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python extend_evidence.py
nice -n 19 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python training_audit.py
nice -n 19 taskset -c 120 /opt/conda/bin/uv run --no-project --python /opt/conda/bin/python -m unittest -v test_diagnosis > unit-tests.log 2>&1
tar -czf evidence.tar.gz summary.json provenance.json input-hashes.json training-audit.json type-review.csv unit-tests.log B?-events.json.gz B?-segments.json.gz B?-deletions.json.gz B?-new-deletions.json.gz B?-examples.json B?-first-segment-differences.json raw-examples.json.gz
nice -n 19 ionice -c 3 bbb cp evidence.tar.gz az://orngwus2cresco/data/boren/outputs/v2611_eval/bias-hotword-diagnosis-20261216/evidence.tar.gz
