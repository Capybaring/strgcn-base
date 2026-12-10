#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_causal_graph_mpgnn.sh [records|activity|mimic|physionet|ushcn|processed-dataset] [--device cuda:2]'
  echo 'INPUT_MODE=FullExo|HistExo|NoExo|compare; DRY_RUN=1 only writes configurations.'
  echo 'Default: all four record datasets, EPOCHS=50; TEMPORAL_GRAPH=1 learns variable/segment time summaries for relation Q/K.'
  echo 'TEMPORAL_GRAPH=0 is the content-only control. Legacy: TEMPORAL_GRAPH=0 TIME_VALUE_GATE=1. MPGNN has no decay.'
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
case "${TIME_VALUE_GATE:-0}" in 0|1) ;; *) echo 'TIME_VALUE_GATE must be 0 or 1'; exit 2 ;; esac
case "${TEMPORAL_GRAPH:-1}" in 0|1) ;; *) echo 'TEMPORAL_GRAPH must be 0 or 1'; exit 2 ;; esac
if [[ "${TEMPORAL_GRAPH:-1}" == 1 && "${TIME_VALUE_GATE:-0}" == 1 ]]; then
  echo 'Temporal graphs replace time-value gates; set TIME_VALUE_GATE=0 or TEMPORAL_GRAPH=0'; exit 2
fi
gate_tag=content_attention
if [[ "${TIME_VALUE_GATE:-0}" == 1 ]]; then gate_tag=time_value_gate; fi
if [[ "${TEMPORAL_GRAPH:-1}" == 1 ]]; then gate_tag=temporal_graph_qk; fi
command=("${PYTHON:-python}" -u scripts/run_causal_graph_mpgnn.py
  --output "${RUN_DIR:-results/causal_graph_mpgnn_${gate_tag}_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --processed-root "${PROCESSED_DATA_ROOT:-./data/processed}"
  --epochs "${EPOCHS:-50}" --seed "${SEED:-3407}"
  --layers "${LAYERS:-1}" --chunk-size "${EDGE_CHUNK:-256}"
  --profile-steps "${PROFILE_STEPS:-0}")
if [[ "${CHECKPOINT_MESSAGES:-0}" == 1 ]]; then command+=(--checkpoint); fi
if [[ "${TEMPORAL_GRAPH:-1}" == 1 ]]; then command+=(--temporal-graph)
else command+=(--no-temporal-graph); fi
if [[ "${TIME_VALUE_GATE:-0}" == 1 ]]; then command+=(--time-value-gate)
else command+=(--no-time-value-gate); fi
if [[ -n "${BATCH_SIZE:-}" ]]; then command+=(--batch-size "$BATCH_SIZE"); fi
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
exec "${command[@]}"
