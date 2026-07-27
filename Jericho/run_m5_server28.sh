#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 ]]; then
  echo "usage: $0 LOG_PATH [runner arguments...]" >&2
  exit 2
fi

log_path=$1
shift
env_file=${JITRL_ENV_FILE:-/home/userpublic/JitRL/Jericho/.env}

if [[ ! -f "$env_file" ]]; then
  echo "missing JitRL environment file: $env_file" >&2
  exit 3
fi

set -a
source "$env_file"
set +a

exec /data/anaconda/bin/conda run \
  --no-capture-output \
  -n jitrl-fuyanzhuo \
  python trajectory_consistent_replay_pilot_runner.py "$@" \
  >"$log_path" 2>&1
