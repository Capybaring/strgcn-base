#!/usr/bin/env bash
# FullExo across all datasets, followed by NoExo; fast point-level decoder.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_tcn_s_graph.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'Defaults: records; FullExo group then NoExo group; BATCH_SIZE=32 TOP_K=2 TCN_LAYERS=8 TCN_KERNEL_SIZE=3 EPOCHS=30.'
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
command=("${PYTHON:-python}" -u scripts/run_joint_graph_transformer.py
  --output "${RUN_DIR:-results/tcn_s_graph_compare/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --association-encoder tcn --no-variable-bias --decoder-mode observation --compare-exogenous
  --tcn-layers "${TCN_LAYERS:-8}" --tcn-kernel-size "${TCN_KERNEL_SIZE:-3}"
  --top-k "${TOP_K:-2}" --layers "${LAYERS:-1}" --batch-size "${BATCH_SIZE:-32}"
  --epochs "${EPOCHS:-30}" --seed "${SEED:-3407}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}" --stream-logs)
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${USE_REVIN:-0}" == 1 ]]; then command+=(--revin); fi
echo 'TCN + S only; fast observation decoder; all FullExo datasets, then all NoExo datasets.'
exec "${command[@]}"
