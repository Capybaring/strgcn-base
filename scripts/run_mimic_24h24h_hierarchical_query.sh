#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
cd "$(dirname "$0")/.."
command=("${PYTHON:-python}" -u scripts/run_mimic_24h24h_hierarchical_query.py
  --device "$DEVICE" --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --epochs "${EPOCHS:-50}" --profile-steps "${PROFILE_STEPS:-0}")
if [[ -n "${RUN_DIR:-}" ]]; then command+=(--output "$RUN_DIR"); fi
case "${DRY_RUN:-0}" in
  1) command+=(--plan-only) ;;
  0) ;;
  *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;;
esac
exec "${command[@]}" "$@"
