#!/usr/bin/env bash
# Restore the 22a8149 MLP-mean + R + S fast observation model.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_mlp_r_graph.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'Default INPUT_MODE=compare: all FullExo datasets, then all NoExo datasets.'
  echo 'INPUT_MODE=NoExo runs only the four Y-history-only controls. BATCH_SIZE=32 TOP_K=2 EPOCHS=30 SEED=3407.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in
  records|all) datasets=(activity mimic physionet ushcn) ;;
  activity|mimic|physionet|ushcn) datasets=("$1") ;;
  *) echo 'Only the four public record datasets are supported'; exit 2 ;;
esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
case "${USE_REVIN:-0}" in 0|1) ;; *) echo 'USE_REVIN must be 0 or 1'; exit 2 ;; esac
mode="${INPUT_MODE:-compare}"
case "$mode" in compare|FullExo|HistExo|NoExo) ;; *) echo 'Invalid INPUT_MODE'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_joint_graph_transformer.py
  --output "${RUN_DIR:-results/mlp_r_graph_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --association-encoder mlp_mean --decoder-mode observation
  --top-k "${TOP_K:-2}" --layers "${LAYERS:-1}" --batch-size "${BATCH_SIZE:-32}"
  --epochs "${EPOCHS:-30}" --seed "${SEED:-3407}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}" --stream-logs)
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${USE_REVIN:-0}" == 1 ]]; then command+=(--revin); fi
echo "MLP + mean summary; R and S retained; fast observation decoder; mode=$mode"
exec "${command[@]}"
