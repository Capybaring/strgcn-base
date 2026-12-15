#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/query_fusion_device.sh"
cd "$(dirname "$0")/.."
command=("${PYTHON:-python}" -u scripts/run_ushcn_all_targets.py
  --device "$DEVICE" --data-root "${TPATCH_DATA_ROOT:-./data/tpatch-data}"
  --profile-steps "${PROFILE_STEPS:-0}")
if [[ -n "${RUN_DIR:-}" ]]; then command+=(--output "$RUN_DIR"); fi
if [[ -n "${EPOCHS:-}" ]]; then command+=(--epochs "$EPOCHS"); fi
case "${DRY_RUN:-0}" in
  1) command+=(--plan-only) ;;
  0) ;;
  *) echo 'DRY_RUN must be 0 or 1'; exit 2 ;;
esac
exec "${command[@]}" "$@"
