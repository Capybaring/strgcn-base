#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_temporal_triple_mpgnn_multiseed.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'Per-variable causal attention, late variable identity, X-X/Y-Y/X-Y mean MPGNN. Seeds 2025/2026/2027; JOBS=1; EPOCHS=50; FUSION_AGGREGATION=mean|attention (X-Y only).'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in records|all) datasets=(activity mimic physionet ushcn) ;; *) datasets=("$1") ;; esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
case "${CHECKPOINT_MESSAGES:-0}" in 0|1) ;; *) echo 'CHECKPOINT_MESSAGES must be 0 or 1'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_temporal_triple_mpgnn_multiseed.py
  --datasets "${datasets[@]}" --device "$DEVICE" --jobs "${JOBS:-1}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --fusion-aggregation "${FUSION_AGGREGATION:-mean}"
  --input-mode "${INPUT_MODE:-FullExo}" --epochs "${EPOCHS:-50}" --profile-steps "${PROFILE_STEPS:-0}")
if [[ -n "${RUN_DIR:-}" ]]; then command+=(--output "$RUN_DIR"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${CHECKPOINT_MESSAGES:-0}" == 1 ]]; then command+=(--checkpoint); fi
exec "${command[@]}"
