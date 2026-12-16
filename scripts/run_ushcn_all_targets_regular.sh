#!/usr/bin/env bash
# USHCN only, all five variables as targets; enforce regular models only.
set -euo pipefail
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_ushcn_all_targets.sh" "$@" \
  --models DAG CrossLinear XLinears
