#!/usr/bin/env bash
# Four record datasets x three regular models, with linear input interpolation.
# Additional arguments are forwarded to run_regular_baselines.py.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."

run_root="${RUN_ROOT:-results/regular_linear_$(date +%Y%m%d_%H%M%S)_$$}"

for dataset in physionet mimic ushcn activity; do
  "${PYTHON:-python}" scripts/run_regular_baselines.py \
    --config "config/TPatchQueryFusion/tpatch/${dataset}.yaml" \
    --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}" \
    --output "${run_root}/${dataset}" \
    --models DAG CrossLinear XLinears \
    --interpolation linear \
    --mode FullExo \
    --device "${DEVICE:-cuda:1}" \
    --seed 3407 "$@"
done
