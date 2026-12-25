#!/usr/bin/env bash
source "$(dirname "${BASH_SOURCE[0]}")/config_prism" "${1:-}"
mode=${2:-train}
run=$RUA9B_RUN_DIR
case "$mode" in
    status)
        shift 2
        exec python3 "$FORMAL16_DIR/grpo_9b_status_prism.py" "$run" "$@"
        ;;
    compose|train)
        if (( $# >= 2 )); then shift 2; else shift; fi
        ;;
    *) echo "Usage: $0 RUN_DIR {compose|train|status} [OPTIONS]" >&2; exit 2 ;;
esac

mkdir -p "$run"
exec 9>"$run/driver_prism.lock"
flock -n 9
if [[ $mode == compose ]]; then
    exec python3 -u "$FORMAL16_DIR/launch_prism.py" compose "$@"
fi
if [[ -e $run/launch-settings_prism.json || -e $run/stop_prism || ! -e $run/compose-settings_prism.json ]]; then
    echo "Train expects a fresh composed run: $run" >&2
    exit 2
fi
: "${FORMAL16_HEAD_IP:?set FORMAL16_HEAD_IP to the head node private IP}"
: "${FORMAL16_WORKER_IP:?set FORMAL16_WORKER_IP to the worker node private IP}"

export RAY_TMPDIR="$CLUSTER_TMP"
deadline=$((SECONDS + ${FORMAL16_READY_TIMEOUT_S:-660}))
finish() {
    status=$?
    printf '%s\n' "$status" >"$run/result_prism"
    touch "$run/stop_prism"
}
trap finish EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
until [[ -f $run/ready0_prism && -f $run/ready1_prism ]]; do
    if (( SECONDS >= deadline )); then
        echo "Both nodes must start node_prism.sh before training. Check the node preflight, Ray and SAM3 logs." >&2
        exit 1
    fi
    sleep 3
done

python3 -u - <<'PY'
import json
import os
from pathlib import Path
import socket
import time

import ray

head, worker = (os.environ[key] for key in ("FORMAL16_HEAD_IP", "FORMAL16_WORKER_IP"))
with socket.socket() as sock:
    sock.bind((head, 0))
ray.init(address=os.environ["RAY_ADDRESS"])
try:
    deadline = time.monotonic() + 80
    while time.monotonic() < deadline:
        alive = {node["NodeManagerAddress"]: node["Resources"] for node in ray.nodes() if node["Alive"]}
        if set(alive) == {head, worker}:
            break
        time.sleep(2)
    else:
        raise RuntimeError(f"Expected exactly the two configured Ray nodes; found {sorted(alive)}")
    expected = {"GPU": 8, "trainer": 8, "libero": 32, "CPU": int(os.environ["FORMAL16_CPUS_PER_NODE"])}
    for ip, resources in alive.items():
        if any(resources.get(name) != count for name, count in expected.items()):
            raise RuntimeError(f"Unexpected Ray resources on {ip}: {resources}")
    run = Path(os.environ["RUA9B_RUN_DIR"])
    (run / "cluster-ok_prism.json").write_text(json.dumps(alive, indent=2) + "\n")
finally:
    ray.shutdown()
PY
python3 -u "$FORMAL16_DIR/launch_prism.py" train "$@"
python3 "$FORMAL16_DIR/grpo_9b_status_prism.py" "$run"
