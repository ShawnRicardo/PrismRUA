#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/config_prism" "${1:-}"
rank=${2:-}
if [[ $rank != 0 && $rank != 1 ]]; then
    echo "Usage: $0 RUN_DIR 0|1" >&2
    exit 2
fi

run=$RUA9B_RUN_DIR
if [[ ! -f $run/compose-check_prism.json || ! -f $run/compose-settings_prism.json || -e $run/stop_prism ]]; then
    echo "Compose a fresh run before starting the Ray nodes: $run" >&2
    exit 2
fi
# Hold a per-node lease even if the shell disconnects while its services are still alive.
exec 8>"$run/node${rank}_prism.lock"
flock -n 8
python3 - "$rank" <<'PY'
import ipaddress
import json
import os
from pathlib import Path
import socket
import sys

i = int(sys.argv[1])
choices = [os.environ[k] for k in ("FORMAL16_HEAD_IP", "FORMAL16_WORKER_IP")]
if len(set(choices)) != 2:
    raise SystemExit("Set distinct FORMAL16_HEAD_IP and FORMAL16_WORKER_IP values.")
for addr in choices:
    ipaddress.IPv4Address(addr)
compose = json.loads((Path(os.environ["RUA9B_RUN_DIR"]) / "compose-settings_prism.json").read_text())
for key in ("FORMAL16_HEAD_IP", "FORMAL16_WORKER_IP", "FORMAL16_CPUS_PER_NODE", "FORMAL16_SAM3_PORT", "RAY_ADDRESS",
            "VERL_ENV", "LIBERO_MESA_DIR", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME"):
    if compose[key] != os.environ[key]:
        raise SystemExit(f"{key} differs from the composed run configuration.")
with socket.socket() as sock:
    sock.bind((choices[i], 0))
PY

ips=("$FORMAL16_HEAD_IP" "$FORMAL16_WORKER_IP")
ip=${ips[$rank]}
pids=()
cleanup() {
    # Signal only the services started by this node entrypoint.
    rm -f "$run/ready${rank}_prism"
    if (( ${#pids[@]} )); then
        kill -TERM "${pids[@]}" 2>/dev/null || :
        wait "${pids[@]}" 2>/dev/null || :
    fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
mkdir -p "$LOCAL_DIR" "$run/preflight${rank}_prism" "$WORK_DIR/tmp/ray-formal16-prism"

selection=$(python3 "$FORMAL16_DIR/gpu_9b_prism.py" --train --count 8 --gpu l20 --log "$run/admission${rank}_prism.jsonl")
read -r devices sam_device <<< "$selection"
export CUDA_VISIBLE_DEVICES="$devices"
source "$FAST_RUA_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
python3 "$FORMAL16_DIR/check_9b_node_prism.py" "$run/preflight${rank}_prism" --devices "$devices"
mv "$run/preflight${rank}_prism/node-preflight.json" "$run/node${rank}_prism.json"

ray_opts=(--address="$RAY_ADDRESS")
if [[ $rank == 0 ]]; then
    python3 - <<'PY'
import os
from pathlib import Path
import secrets

path = Path(os.environ["RAY_AUTH_TOKEN_PATH"])
try:
    with path.open("x") as out:
        out.write(secrets.token_hex(32))
except FileExistsError:
    if not path.stat().st_size:
        raise
PY
    ray_opts=(--head --port="$FORMAL16_RAY_PORT" --include-dashboard=false
              --object-spilling-directory="$WORK_DIR/tmp/ray-formal16-prism")
else
    deadline=$((SECONDS + ${FORMAL16_READY_TIMEOUT_S:-660}))
    until [[ -f $run/ready0_prism ]]; do
        [[ ! -e $run/stop_prism && $SECONDS -lt $deadline ]] || {
            echo "Timed out waiting for the head Ray node" >&2
            exit 1
        }
        sleep 2
    done
fi
[[ ! -e $run/stop_prism ]] || exit 1
test -s "$RAY_AUTH_TOKEN_PATH"

export RAY_TMPDIR="$CLUSTER_TMP"
cd "$FAST_RUA_ROOT"
PYTHONPATH="$FAST_RUA_ROOT/src/fast_rua/utils/sitecustomize:$FAST_RUA_ROOT${PYTHONPATH:+:$PYTHONPATH}" \
    env -u RAY_ADDRESS ray start --block --disable-usage-stats --node-ip-address="$ip" \
    --num-cpus="$FORMAL16_CPUS_PER_NODE" --num-gpus=8 --resources='{"trainer":8,"libero":32}' \
    --temp-dir="$CLUSTER_TMP" --object-store-memory="$FORMAL16_OBJECT_STORE_BYTES" "${ray_opts[@]}" \
    >"$run/ray${rank}_prism.log" 2>&1 &
pids+=("$!")
CUDA_VISIBLE_DEVICES="$sam_device" "$SAM3_PYTHON" "$FAST_RUA_ROOT/harness/services/sam3_server.py" \
    --port "$FORMAL16_SAM3_PORT" --checkpoint "$SAM3_CHECKPOINT_PATH" >"$run/sam${rank}_prism.log" 2>&1 &
pids+=("$!")
TZ=UTC nvidia-smi --id="$devices" --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu \
    --format=csv,noheader,nounits --loop-ms=2000 >"$run/gpu${rank}_prism.csv" &
pids+=("$!")

deadline=$((SECONDS + ${FORMAL16_READY_TIMEOUT_S:-660}))
while [[ ! -e $run/stop_prism ]]; do
    kill -0 "${pids[0]}" "${pids[1]}" || { echo "Inspect ray${rank}_prism.log and sam${rank}_prism.log" >&2; exit 1; }
    if [[ -f $run/ready${rank}_prism ]]; then
        sleep 3
    elif (( SECONDS >= deadline )); then
        echo "Ray or SAM3 did not become ready on rank $rank" >&2
        exit 1
    elif curl -fs --max-time 2 "$RUA9B_SAM3_URL/health" | grep -Eq '"ok"[[:space:]]*:[[:space:]]*true'; then
        if timeout 10 ray status --address="$RAY_ADDRESS" >/dev/null 2>&1; then
            touch "$run/ready${rank}_prism"
        else
            sleep 2
        fi
    else
        sleep 2
    fi
done
