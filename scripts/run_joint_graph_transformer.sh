#!/usr/bin/env bash
# Complete forecasting network: historical encoder + target-query decoder.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf '%s\n' \
    'Usage: bash scripts/run_joint_graph_transformer.sh [all|records|activity|mimic|physionet|ushcn|dist] [--device cuda:1]' \
    'Default: all five datasets; Top-K=2; mean pooling before/after graph; relation-guided decoder; FullExo known future X.' \
    'Optional: DECODER_MODE=associated|observation OPTIMIZE_OBSERVATION=0|1 TOP_K=2 INPUT_MODE=FullExo|HistExo|NoExo MEMORY_LEVEL=variable|observation USE_REVIN=1 REVIN_EPS=1e-5 LAYERS=1 BATCH_SIZE=32 EPOCHS=30 PYTHON TPATCH_DATA_ROOT DIST_DATA_PATH RUN_DIR DRY_RUN=1 NO_EXOGENOUS=1.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector; see --help' >&2; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-all}" in
  all) datasets=(activity mimic physionet ushcn dist) ;;
  records) datasets=(activity mimic physionet ushcn) ;;
  activity|mimic|physionet|ushcn) datasets=("$1") ;;
  dist|DIST) datasets=(dist) ;;
  *) echo 'Unknown dataset; see --help' >&2; exit 2 ;;
esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1' >&2; exit 2 ;; esac
case "${NO_EXOGENOUS:-0}" in 0|1) ;; *) echo 'NO_EXOGENOUS must be 0 or 1' >&2; exit 2 ;; esac
case "${USE_REVIN:-0}" in 0|1) ;; *) echo 'USE_REVIN must be 0 or 1' >&2; exit 2 ;; esac
case "${MEMORY_LEVEL:-variable}" in variable|observation) ;; *) echo 'MEMORY_LEVEL must be variable or observation' >&2; exit 2 ;; esac
case "${DECODER_MODE:-associated}" in associated|observation) ;; *) echo 'DECODER_MODE must be associated or observation' >&2; exit 2 ;; esac
case "${OPTIMIZE_OBSERVATION:-1}" in 0|1) ;; *) echo 'OPTIMIZE_OBSERVATION must be 0 or 1' >&2; exit 2 ;; esac
query_memory="${MEMORY_LEVEL:-variable}"
result_group=joint_graph_transformer
if [[ "${DECODER_MODE:-associated}" == observation ]]; then
  query_memory=observation
  result_group=joint_graph_observation_decoder
fi
output="${RUN_DIR:-results/${result_group}/$(date +%Y%m%d_%H%M%S)_$$}"
command=("${PYTHON:-python}" -u scripts/run_joint_graph_transformer.py
  --output "$output" --datasets "${datasets[@]}" --device "$DEVICE"
  --layers "${LAYERS:-1}" --batch-size "${BATCH_SIZE:-32}" --epochs "${EPOCHS:-30}"
  --revin-eps "${REVIN_EPS:-1e-5}"
  --memory-level "$query_memory" --decoder-mode "${DECODER_MODE:-associated}"
  --top-k "${TOP_K:-2}" --input-mode "${INPUT_MODE:-FullExo}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --dist-data "${DIST_DATA_PATH:-./data/processed/DIST.npz}" --stream-logs)
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${NO_EXOGENOUS:-0}" == 1 ]]; then command+=(--no-exogenous); fi
if [[ "${USE_REVIN:-0}" == 1 ]]; then command+=(--revin); fi
if [[ "${OPTIMIZE_OBSERVATION:-1}" == 0 ]]; then command+=(--no-observation-optimization); fi
printf 'JointGraphTransformer: %s datasets; %s encoder layer(s); input %s; Top-K %s; output %s\n' "${#datasets[@]}" "${LAYERS:-1}" "${INPUT_MODE:-FullExo}" "${TOP_K:-2}" "$output"
printf 'Query memory: %s; decoder mode: %s\n' "$query_memory" "${DECODER_MODE:-associated}"
if [[ "${DECODER_MODE:-associated}" == observation ]]; then
  printf 'Observation optimization: %s\n' "${OPTIMIZE_OBSERVATION:-1}"
fi
printf 'RevIN: %s (eps=%s)\n' "${USE_REVIN:-0}" "${REVIN_EPS:-1e-5}"
exec "${command[@]}"
