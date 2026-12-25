#!/usr/bin/env bash
# Run this entrypoint from the A800 allocation. Each smoke attempt has independent logs/checkpoints.
set -Eeuo pipefail
here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
if [[ ! -e /file_system && ! -L /file_system && -d /vepfs && -d /efs ]]; then
  ln -s / /file_system
fi
source "$here/../env.sh"

export GPU=a800
export RUA9B_GPU_COUNT=${RUA9B_GPU_COUNT:-4}
case "$RUA9B_GPU_COUNT" in
  4) devices=0,1,2,3; default_batch=16; run_name=rl_9b_libero_all_a800 ;;
  8) devices=0,1,2,3,4,5,6,7; default_batch=64; run_name=rl_9b_libero_all_a800_8gpu ;;
  *) echo "RUA9B_GPU_COUNT must be 4 or 8" >&2; exit 2 ;;
esac
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-$devices}
export RUA9B_VERL_ENV=${RUA9B_VERL_ENV:-$WORK_DIR/envs/verl-sm80}
export RUA9B_MESA_DIR=${RUA9B_MESA_DIR:-$WORK_DIR/envs/mesa-a800-egl}
export RUA9B_SPLIT=${RUA9B_SPLIT:-libero_all}
export BATCH=${BATCH:-$default_batch} N=${N:-8} TP=${TP:-1}
export RUA_HARNESS_SERVER_N=${RUA_HARNESS_SERVER_N:-$((4 * RUA9B_GPU_COUNT))}
export SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-4}
export ROLLOUT_GPU_MEMORY_UTILIZATION=${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.65}
export INITIAL_STATE_SAMPLING=${INITIAL_STATE_SAMPLING:-true}
export MAX_PROMPT=${MAX_PROMPT:-12288} MAX_RESPONSE=${MAX_RESPONSE:-20480}
export FSDP=${FSDP:-$RUA9B_GPU_COUNT} SP=${SP:-1}
export ACTOR_DYNAMIC_BSZ=${ACTOR_DYNAMIC_BSZ:-true}

base=$WORK_DIR/runs/${run_name}_prism
entry=$here/run_grpo_9b_a800_4gpu_prism.sh
status=$here/grpo_9b_status_prism.py

case "${1:-train}" in
  preflight)
    export RUA9B_RUN_DIR=${RUA9B_RUN_DIR:-$base} DRY_RUN=0
    exec bash "$entry" --preflight
    ;;
  compose)
    export RUA9B_RUN_DIR=${RUA9B_RUN_DIR:-$base} DRY_RUN=1 STEPS=${STEPS:-2} SAVE_FREQ=${SAVE_FREQ:-1}
    exec bash "$entry"
    ;;
  smoke)
    export STEPS=2 SAVE_FREQ=1 DRY_RUN=0
    mkdir -p "$base"
    smoke_parent=$(mktemp -d "$base/smoke-XXXXXXXX")
    echo "Smoke attempts: $smoke_parent"
    for tier in {1..9}; do
      export RUA9B_RUN_DIR=$smoke_parent/tier-$tier
      if bash "$entry"; then
        python3 "$status" "$RUA9B_RUN_DIR" --require-smoke
        # Reuse the same admission rule to verify the previous actors released these GPUs.
        for attempt in {1..12}; do
          if python3 "$here/gpu_9b.py" --gpu a800 --train --count "$RUA9B_GPU_COUNT" \
            --log "$RUA9B_RUN_DIR/gpu-release.jsonl" >/dev/null 2>&1; then
            break
          fi
          if (( attempt == 12 )); then
            echo "GPU release could not be verified. See $RUA9B_RUN_DIR/gpu-release.jsonl." >&2
            exit 1
          fi
          sleep 5
        done
        python3 - "$base" "$RUA9B_RUN_DIR" <<'PY'
import json
import sys
from pathlib import Path
base, run = map(Path, sys.argv[1:])
settings = json.loads((run / "launch-settings.json").read_text())
tmp = base / ".accepted-smoke.tmp"
tmp.write_text(json.dumps({"run": str(run), "settings": settings}, indent=2) + "\n")
tmp.replace(base / "accepted-smoke.json")
PY
        exit 0
      fi
      failure=$(python3 "$status" "$RUA9B_RUN_DIR" --classify-oom)
      case "$failure" in
        rollout)
          if [[ "$ROLLOUT_GPU_MEMORY_UTILIZATION" == 0.65 ]]; then
            export ROLLOUT_GPU_MEMORY_UTILIZATION=0.55
          elif (( SESSIONS_PER_REPLICA > 2 )); then
            export SESSIONS_PER_REPLICA=2
          else
            break
          fi
          ;;
        actor|sync)
          if [[ "$failure" == actor && "$ACTOR_DYNAMIC_BSZ" == true ]]; then
            export ACTOR_DYNAMIC_BSZ=false
          elif (( BATCH > 32 )); then
            export BATCH=32
          elif (( BATCH > 16 )); then
            export BATCH=16
          elif (( BATCH > 8 )); then
            export BATCH=8
          elif (( BATCH > 4 )); then
            export BATCH=4
          elif [[ "$TP" == 1 ]]; then
            export TP=2
            # The aggregate replica cap must still fit one group.
            export SESSIONS_PER_REPLICA=4
          else
            break
          fi
          ;;
        *) break ;;
      esac
      echo "Confirmed $failure CUDA OOM. Next tier: batch=$BATCH tp=$TP dynamic-batch=$ACTOR_DYNAMIC_BSZ sessions=$SESSIONS_PER_REPLICA vLLM-memory=$ROLLOUT_GPU_MEMORY_UTILIZATION"
      sleep 5
    done
    echo "Smoke acceptance blocked. See $smoke_parent and the last attempt's driver.log." >&2
    exit 1
    ;;
  train)
    export DRY_RUN=0 STEPS=${STEPS:-40} SAVE_FREQ=${SAVE_FREQ:-5}
    exec bash "$entry"
    ;;
  status) exec python3 "$status" "${2:-${RUA9B_RUN_DIR:-$base}}" ;;
  *) echo "Usage: $0 {preflight|compose|smoke|train|status [run-dir]}" >&2; exit 2 ;;
esac
