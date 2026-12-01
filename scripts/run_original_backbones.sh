#!/usr/bin/env bash
# Native networks, all-variable history, endogenous-only supervision/evaluation.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
cd "$(dirname "$0")/.."
if (( $# > 2 )); then
  echo 'Usage: bash scripts/run_original_backbones.sh [all|tpatchgnn|hipatch|mtand] [all|activity|mimic|physionet|ushcn|dist] [--device cuda:1]' >&2
  exit 2
fi
case "${1:-all}" in
  all) models=(TPatchQueryFusion HiPatchQueryFusion MTANQueryFusion) ;;
  tpatchgnn) models=(TPatchQueryFusion) ;;
  hipatch) models=(HiPatchQueryFusion) ;;
  mtand|mtan) models=(MTANQueryFusion) ;;
  *) echo 'Choose all, tpatchgnn, hipatch or mtand' >&2; exit 2 ;;
esac
case "${2:-records}" in
  records) datasets=(activity mimic physionet ushcn) ;;
  all) datasets=(activity mimic physionet ushcn dist) ;;
  activity|mimic|physionet|ushcn) datasets=("$2") ;;
  dist|DIST) datasets=(dist) ;;
  *) echo 'Choose all, activity, mimic, physionet, ushcn or dist' >&2; exit 2 ;;
esac
data_root="${TPATCH_DATA_ROOT:-./data/tpatch-data}"
dist_data="${DIST_DATA_PATH:-./data/processed/DIST.npz}"
for dataset in "${datasets[@]}"; do
  if [[ "$dataset" == dist ]]; then
    if [[ ! -f "$dist_data" ]]; then echo "Missing DIST archive: $dist_data" >&2; exit 2; fi
  elif [[ ! -d "$data_root/$dataset/processed" ]]; then
    echo "Missing dataset directory: $data_root/$dataset/processed" >&2
    exit 2
  fi
done
case "${DRY_RUN:-0}" in
  0|1) ;;
  *) echo 'DRY_RUN must be 0 or 1' >&2; exit 2 ;;
esac
output="${RUN_DIR:-results/query_fusion/original_y_supervision_$(date +%Y%m%d_%H%M%S)_$$}"
command=("${PYTHON:-python}" -u scripts/run_query_fusion.py
  --data-root "$data_root" --dist-data "$dist_data" --output "$output" --device "${DEVICE:-cuda:0}"
  --backbones "${models[@]}" --datasets "${datasets[@]}"
  --variants original --seeds 3407 --epochs 30
  --input-mode FullExo --backbone-history yx --stream-logs)
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
printf 'Original backbones: all-variable history, endogenous-only training/evaluation.\n'
printf 'Output: %s\n' "$output"
exec "${command[@]}"
