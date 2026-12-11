#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_triple_mpgnn.sh [records|activity|mimic|physionet|ushcn|processed-dataset] [--device cuda:2]'
  echo 'INPUT_MODE=FullExo|HistExo|NoExo|compare; DRY_RUN=1 only writes configurations.'
  echo 'Default LAG_DCF=0: independent causal MPGNN features for X/Y, then X->Y MPGNN; query attention is retained.'
  echo 'FUSION_AGGREGATION=mean|attention (default mean); attention changes only fusion weights and requires LAG_DCF=0.'
  echo 'TIME_DECAY=0 (default); EPOCHS=50; DCF_BINS=17 DCF_MAX_LAG_FRACTION=0.5 DCF_MIN_PAIRS=5 LAG_STRENGTH=0.5.'
  echo 'Default dataset batch sizes: USHCN=192, others=32. Explicit BATCH_SIZE overrides all selected datasets.'
  echo 'PROFILE_STEPS=5 prints the first five batch timings; CHECKPOINT_MESSAGES=1 enables attention recomputation.'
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
case "${CHECKPOINT_MESSAGES:-0}" in 0|1) ;; *) echo 'CHECKPOINT_MESSAGES must be 0 or 1'; exit 2 ;; esac
case "${TIME_DECAY:-0}" in 0|1) ;; *) echo 'TIME_DECAY must be 0 or 1'; exit 2 ;; esac
case "${LAG_DCF:-0}" in 0|1) ;; *) echo 'LAG_DCF must be 0 or 1'; exit 2 ;; esac
decay_tag=no_time_decay
aggregation="${FUSION_AGGREGATION:-mean}"
case "$aggregation" in mean|attention) ;; *) echo 'Invalid FUSION_AGGREGATION'; exit 2 ;; esac
if [[ "$aggregation" == attention && "${LAG_DCF:-0}" == 1 ]]; then
  echo 'Attention aggregation requires LAG_DCF=0'; exit 2
fi
if [[ "${TIME_DECAY:-0}" == 1 ]]; then decay_tag=time_decay; fi
if [[ "${LAG_DCF:-0}" == 1 ]]; then decay_tag="dcf_lag_${decay_tag}"; fi
if [[ "$aggregation" == attention ]]; then decay_tag="attention_aggregation_${decay_tag}"; fi
command=("${PYTHON:-python}" -u scripts/run_triple_mpgnn.py
  --output "${RUN_DIR:-results/triple_mpgnn_${decay_tag}_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --fusion-aggregation "$aggregation"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --processed-root "${PROCESSED_DATA_ROOT:-./data/processed}"
  --epochs "${EPOCHS:-50}" --seed "${SEED:-3407}"
  --layers "${LAYERS:-1}" --chunk-size "${EDGE_CHUNK:-256}"
  --profile-steps "${PROFILE_STEPS:-0}"
  --dcf-bins "${DCF_BINS:-17}" --dcf-max-lag-fraction "${DCF_MAX_LAG_FRACTION:-0.5}"
  --dcf-min-pairs "${DCF_MIN_PAIRS:-5}" --dcf-min-observations "${DCF_MIN_OBSERVATIONS:-3}"
  --lag-strength "${LAG_STRENGTH:-0.5}" --lag-bandwidth-bins "${LAG_BANDWIDTH_BINS:-1.0}")
if [[ "${LAG_DCF:-0}" == 1 ]]; then command+=(--dcf-lag)
else command+=(--no-dcf-lag); fi
if [[ "${CHECKPOINT_MESSAGES:-0}" == 1 ]]; then command+=(--checkpoint); fi
if [[ "${TIME_DECAY:-0}" == 1 ]]; then command+=(--time-decay); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
