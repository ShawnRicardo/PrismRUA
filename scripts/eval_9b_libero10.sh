#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
export GPU=${GPU:-l20}
mode=${1:-pilot}
if [[ $# -gt 0 ]]; then shift; fi
case "$mode" in pilot|suite) ;; *) echo 'usage: eval_9b_libero10.sh pilot|suite [--compose]' >&2; exit 2 ;; esac
args=()
if [[ ${DRY_RUN:-0} == 1 ]]; then args+=(--compose); fi
exec python3 "$RUA_PROJECT/scripts/launch_9b.py" "$mode" "${args[@]}" "$@"
