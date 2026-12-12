#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_causal_graph_mpgnn_multiseed.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'Fixed seeds: 2025 2026 2027. Two causal attention feature streams + mean X->Y MPGNN; DCF off; unchanged queries.'
  echo 'TIME_DECAY=1 enables the original additive time-decay bias in feature attention; default 0.'
  echo 'JOBS=3 runs all seeds concurrently on the selected device; JOBS=1 runs them sequentially.'
  echo 'USHCN batch=192; other datasets=32. EPOCHS=50, INPUT_MODE=FullExo by default.'
  echo 'DRY_RUN=1 writes 12 configurations without training; RUN_DIR selects the new output directory.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in
  records|all) datasets=(activity mimic physionet ushcn) ;;
  *) datasets=("$1") ;;
esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
case "${CHECKPOINT_MESSAGES:-0}" in 0|1) ;; *) echo 'CHECKPOINT_MESSAGES must be 0 or 1'; exit 2 ;; esac
case "${TIME_DECAY:-0}" in 0|1) ;; *) echo 'TIME_DECAY must be 0 or 1'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_causal_graph_mpgnn_multiseed.py
  --datasets "${datasets[@]}" --device "$DEVICE" --jobs "${JOBS:-3}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --input-mode "${INPUT_MODE:-FullExo}" --epochs "${EPOCHS:-50}" --profile-steps "${PROFILE_STEPS:-0}")
if [[ -n "${RUN_DIR:-}" ]]; then command+=(--output "$RUN_DIR"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${CHECKPOINT_MESSAGES:-0}" == 1 ]]; then command+=(--checkpoint); fi
if [[ "${TIME_DECAY:-0}" == 1 ]]; then command+=(--time-decay); fi
exec "${command[@]}"
