#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_mpgnn_attention.sh [records|activity|mimic|physionet|ushcn|processed-dataset] [--device cuda:2]'
  echo 'Two independent causal MPGNN feature streams, historical X->Y graph attention, unchanged query attention.'
  echo 'No GRU, time decay, DCF or neural relation matrix. LAG_DCF/TIME_DECAY must be 0 or unset.'
  echo 'Default: all four record datasets, EPOCHS=50, USHCN batch=192 and others=32. BATCH_SIZE overrides all selected datasets.'
  echo 'INPUT_MODE=FullExo|HistExo|NoExo|compare; DRY_RUN=1 only writes configurations; CHECKPOINT_MESSAGES=1 saves attention memory.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in records|all) datasets=(activity mimic physionet ushcn);; *) datasets=("$1");; esac
mode="${INPUT_MODE:-FullExo}"
case "$mode" in FullExo|HistExo|NoExo|compare) ;; *) echo 'Invalid INPUT_MODE'; exit 2;; esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2;; esac
case "${CHECKPOINT_MESSAGES:-0}" in 0|1) ;; *) echo 'CHECKPOINT_MESSAGES must be 0 or 1'; exit 2;; esac
if [[ "${LAG_DCF:-0}" != 0 || "${TIME_DECAY:-0}" != 0 ]]; then
  echo 'MPGNNAttention has no DCF/relation matrix or time decay; unset LAG_DCF/TIME_DECAY or set both to 0'; exit 2
fi
command=("${PYTHON:-python}" -u scripts/run_mpgnn_attention.py
  --output "${RUN_DIR:-results/mpgnn_attention_no_time_decay_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --processed-root "${PROCESSED_DATA_ROOT:-./data/processed}"
  --epochs "${EPOCHS:-50}" --seed "${SEED:-3407}"
  --layers "${LAYERS:-1}" --chunk-size "${EDGE_CHUNK:-256}"
  --profile-steps "${PROFILE_STEPS:-0}" --no-dcf-lag)
if [[ "${CHECKPOINT_MESSAGES:-0}" == 1 ]]; then command+=(--checkpoint); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
