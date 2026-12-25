#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
source "$here/../env.sh"
export GPU=${GPU:-a800}
export RUA9B_SPLIT=${RUA9B_SPLIT:-libero_all}
args=()
if [[ ${DRY_RUN:-0} == 1 ]]; then args+=(--compose); fi
exec python3 "$RUA_PROJECT/scripts/launch_9b_prism.py" train "${args[@]}" "$@"
