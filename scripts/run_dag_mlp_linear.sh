#!/usr/bin/env bash
# Historical X/Y backbone, then linearly aligned known-X output MLP fusion.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_dag_mlp_linear.sh [all|tpatchgnn|hipatch|mtand] [records|activity|mimic|physionet|ushcn] [--device cuda:0]'
  echo 'Defaults: all records; dataset batch sizes (USHCN=192, others=32); EPOCHS=30 SEED=3407.'
  echo 'BATCH_SIZE explicitly overrides every selected dataset. Optional: PYTHON TPATCH_DATA_ROOT RUN_DIR DRY_RUN=1.'
  exit 0
fi
if (( $# > 2 )); then echo 'Expected backbone and dataset selectors' >&2; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-all}" in
  all) backbones=(TPatchQueryFusion HiPatchQueryFusion MTANQueryFusion) ;;
  tpatchgnn) backbones=(TPatchQueryFusion) ;;
  hipatch) backbones=(HiPatchQueryFusion) ;;
  mtan|mtand) backbones=(MTANQueryFusion) ;;
  *) echo 'Unknown backbone' >&2; exit 2 ;;
esac
case "${2:-records}" in
  records|all) datasets=(activity mimic physionet ushcn) ;;
  activity|mimic|physionet|ushcn) datasets=("$2") ;;
  *) echo 'Only the four record datasets are supported by this launcher' >&2; exit 2 ;;
esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1' >&2; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_query_fusion.py
  --output "${RUN_DIR:-results/dag_mlp_linear/$(date +%Y%m%d_%H%M%S)_$$}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --device "$DEVICE" --backbones "${backbones[@]}" --datasets "${datasets[@]}"
  --variants dag_mlp_linear --input-mode FullExo --backbone-history yx
  --seeds "${SEED:-3407}" --epochs "${EPOCHS:-30}" --stream-logs)
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
