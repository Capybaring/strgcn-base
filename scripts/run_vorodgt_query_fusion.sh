#!/usr/bin/env bash
# Simplified absolute-density VoroDGT, not the legacy relative-density star.
set -euo pipefail
if [[ "${1:-}" == --help || "${1:-}" == -h ]]; then
  printf '%s\n' \
    'Usage: bash scripts/run_vorodgt_query_fusion.sh [tpatchgnn|hipatch|mtand|all|all_six] [all|activity|mimic|physionet|ushcn|dist] [--device cuda:1]' \
    'COMPARE=1 runs vorodgt_no_density and vorodgt; both use two star layers.' \
    'Raw absolute density -> phi -> d_i; eta([d_i,existing variable embedding]); no reference fitting.' \
    'Optional: BATCH_SIZE, TPATCH_DATA_ROOT, DIST_DATA_PATH, RUN_DIR, PYTHON, DRY_RUN=1.'
  exit 0
fi
export VORONOI_VARIANT=vorodgt
exec bash "$(dirname "${BASH_SOURCE[0]}")/run_voronoi_query_fusion.sh" "$@"
