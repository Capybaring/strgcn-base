#!/usr/bin/env bash
set -euo pipefail
# Fixed ablation: restore the original logit bias, never DCF or decay in MPGNN.
export TIME_DECAY=1
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  echo 'This decay entry fixes TIME_DECAY=1: original additive logit bias in X/Y feature attention.'
fi
exec bash "$(dirname "$0")/run_causal_graph_mpgnn_multiseed.sh" "$@"
