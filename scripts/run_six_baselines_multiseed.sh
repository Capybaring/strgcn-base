#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_six_baselines_multiseed.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'DAG/CrossLinear/XLinears: existing linear regularization; t-PatchGNN/Hi-Patch/mTAND: existing dag_mlp_linear.'
  echo 'Seeds 2025/2026/2027; JOBS=1 sequential seeds (override JOBS=3 for concurrency); GROUP=all|regular|irregular; USHCN batch=192, others=32.'
  echo 'Epochs and early stopping retain original config defaults. Optional EPOCHS override; DRY_RUN=1 plans only.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in records|all) datasets=(activity mimic physionet ushcn) ;; *) datasets=("$1") ;; esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_six_baselines_multiseed.py
  --datasets "${datasets[@]}" --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --device "$DEVICE" --jobs "${JOBS:-1}" --group "${GROUP:-all}")
if [[ -n "${RUN_DIR:-}" ]]; then command+=(--output "$RUN_DIR"); fi
if [[ -n "${EPOCHS:-}" ]]; then command+=(--epochs "$EPOCHS"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
