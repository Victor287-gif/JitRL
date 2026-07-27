#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 LOG_PATH [runner arguments...]" >&2
  exit 2
fi

log_path=$1
shift

exec /data/anaconda/bin/conda run \
  --no-capture-output \
  -n jitrl-fuyanzhuo \
  python trajectory_consistent_replay_pilot_runner.py "$@" \
  >"$log_path" 2>&1
