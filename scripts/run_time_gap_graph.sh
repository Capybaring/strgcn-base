#!/usr/bin/env bash
# Two causal graph stages with edge time gaps and variable identity embeddings.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'Usage: bash scripts/run_time_gap_graph.sh [records|activity|mimic|physionet|ushcn] [--device cuda:2]'
  echo 'Default: FullExo, batch=32, two graph layers, 30 epochs, seed=3407, RevIN off.'
  echo 'Default EDGE_SCORE_MODE=dot_linear: QK/sqrt(d) + Linear(time gap); pair_mlp reproduces v1.'
  echo 'INPUT_MODE=NoExo runs the matching Y-history-only control; compare runs all FullExo then all NoExo.'
  exit 0
fi
if (( $# > 1 )); then echo 'Expected one dataset selector'; exit 2; fi
cd "$(dirname "$0")/.."
case "${1:-records}" in
  records|all) datasets=(activity mimic physionet ushcn) ;;
  activity|mimic|physionet|ushcn) datasets=("$1") ;;
  *) echo 'Only the four public record datasets are supported'; exit 2 ;;
esac
case "${DRY_RUN:-0}" in 0|1) ;; *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;; esac
case "${USE_REVIN:-0}" in 0|1) ;; *) echo 'USE_REVIN must be 0 or 1'; exit 2 ;; esac
mode="${INPUT_MODE:-FullExo}"
case "$mode" in compare|FullExo|HistExo|NoExo) ;; *) echo 'Invalid INPUT_MODE'; exit 2 ;; esac
score="${EDGE_SCORE_MODE:-dot_linear}"
case "$score" in dot_linear|pair_mlp) ;; *) echo 'Invalid EDGE_SCORE_MODE'; exit 2 ;; esac
command=("${PYTHON:-python}" -u scripts/run_joint_graph_transformer.py
  --output "${RUN_DIR:-results/time_gap_graph_${score}_${mode}/$(date +%Y%m%d_%H%M%S)_$$}"
  --datasets "${datasets[@]}" --device "$DEVICE" --staged-time-gap --no-variable-bias
  --edge-score-mode "$score"
  --decoder-mode observation --edge-hidden-dim "${EDGE_DIM:-8}" --edge-chunk-size "${EDGE_CHUNK:-64}" --batch-size "${BATCH_SIZE:-32}"
  --epochs "${EPOCHS:-30}" --seed "${SEED:-3407}"
  --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}" --stream-logs)
if [[ "$mode" == compare ]]; then command+=(--compare-exogenous)
else command+=(--input-mode "$mode"); fi
if [[ "${DRY_RUN:-0}" == 1 ]]; then command+=(--plan-only); fi
if [[ "${USE_REVIN:-0}" == 1 ]]; then command+=(--revin); fi
echo "Two-stage time-gap graph: score=$score; within-role then X->Y; causal graph edges; variable embeddings; mode=$mode"
exec "${command[@]}"
