#!/usr/bin/env bash
# main.py writes failure.json and returns 86 only for a recognized memory error.
# Preserve all other failures and user interruptions under the caller's set -e.
EXPERIMENT_OOM_SKIPPED=0

run_allow_oom() {
  local experiment_code=0
  "$@" || experiment_code=$?
  if [[ "$experiment_code" == 86 ]]; then
    EXPERIMENT_OOM_SKIPPED=$((EXPERIMENT_OOM_SKIPPED + 1))
    echo 'EXPERIMENT_OOM: skipped failed experiment; continuing without changing batch size' >&2
    return 0
  fi
  return "$experiment_code"
}

finish_oom_queue() {
  local experiment_complete=true
  if (( EXPERIMENT_OOM_SKIPPED )); then experiment_complete=false; fi
  printf 'EXPERIMENT_QUEUE_RESULT {"returncode":0,"oom_runs":%d,"failed_non_oom":0,"complete":%s}\n' "$EXPERIMENT_OOM_SKIPPED" "$experiment_complete"
}
