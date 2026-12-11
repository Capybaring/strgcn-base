#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_decay_mpgnn.sh [records|activity|mimic|physionet|ushcn|processed-dataset] [--device cuda:2]'
  echo 'INPUT_MODE=FullExo|HistExo|NoExo|compare; DRY_RUN=1 only writes configurations.'
  echo 'Both streams: decay memory + causal MPGNN, including cross-variable X edges.'
  echo 'Fusion: X->Y routed graph attention. Default batches: USHCN=192, other records=32; explicit BATCH_SIZE overrides them.'
  echo 'PROFILE_STEPS=5 prints the first five batch timings; CHECKPOINT_MESSAGES=0 disables recomputation.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in
  records|all) datasets=(activity mimic physionet ushcn) ;;
  *) datasets=("$1") ;;
esac
mode="${INPUT_MODE:-FullExo}"
case "$mode" in FullExo|HistExo|NoExo|compare) ;; *) echo 'Invalid INPUT_MODE'; exit 2 ;; esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
case "${CHECKPOINT_MESSAGES:-1}" in 0|1) ;; *) echo 'CHECKPOINT_MESSAGES must be 0 or 1'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_decay_mpgnn.py
  --output "${RUN_DIR:-results/decay_mpgnn_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --processed-root "${PROCESSED_DATA_ROOT:-./data/processed}"
  --epochs "${EPOCHS:-30}" --seed "${SEED:-3407}"
  --layers "${LAYERS:-1}" --chunk-size "${EDGE_CHUNK:-64}"
  --profile-steps "${PROFILE_STEPS:-0}")
if [[ "${CHECKPOINT_MESSAGES:-1}" == 0 ]]; then command+=(--no-checkpoint); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
