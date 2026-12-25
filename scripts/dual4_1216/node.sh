#!/bin/bash
source "$(dirname "$0")/config" "$1"
v=$1; r=$2
ips=(192.0.2.1 192.0.2.2)
ip=${ips[$r]}
test "$(hostname)" = "VM-78-${ip##*.}-ubuntu"
test -f "$v/compose-check.json"
python3 scripts/gpu_9b.py --train --count 8 --gpu auto --log "$v/admission$r.json"
mkdir -p "$v/pre$r"
RUA_HARNESS_PYTHON="$WORK_DIR/envs/9b-runtime/harness/bin/python" RUA_HARNESS_LIBERO_PYTHON="$WORK_DIR/envs/9b-runtime/bench-libero/bin/python" RUA_HARNESS_LIBERO_ENV="$WORK_DIR/envs/9b-runtime/libero-env.sh" LIBERO_MESA_DIR="$WORK_DIR/envs/mesa" python3 scripts/check_9b_node.py "$v/pre$r" --devices 0,1,2,3,4,5,6,7
cp "$v/pre$r/node-preflight.json" "$v/node$r.json"
export RAY_TMPDIR=$CLUSTER_TMP LOCAL_DIR="$CLUSTER_TMP/local"
mkdir -p "$LOCAL_DIR"
unset RAY_ADDRESS
source "$FAST_RUA_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
cd "$FAST_RUA_ROOT"
opts=(--head --port=24916 --include-dashboard=false)
if [ "$r" = 1 ]; then opts=(--address=192.0.2.1:24916); fi
cleanup(){
 for p in $mon $sam $server; do kill -TERM "$p" 2>/dev/null || :; done
 wait || :
}
trap cleanup EXIT
PYTHONPATH="$FAST_RUA_ROOT/src/fast_rua/utils/sitecustomize:$FAST_RUA_ROOT:$PYTHONPATH" ray start --block --disable-usage-stats --node-ip-address="$ip" --num-cpus=96 --num-gpus=8 --resources='{"trainer":8,"libero":32}' --temp-dir="$CLUSTER_TMP" --object-store-memory=8589934592 "${opts[@]}" >"$v/ray$r.log" 2>&1 &
server=$!
CUDA_VISIBLE_DEVICES=7 "$SAM3_PYTHON" "$FAST_RUA_ROOT/harness/services/sam3_server.py" --port 29416 --checkpoint "$SAM3_CHECKPOINT_PATH" >"$v/sam$r.log" 2>&1 &
sam=$!
TZ=UTC nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu --format=csv,noheader,nounits --loop-ms=2000 >"$v/gpu$r.csv" &
mon=$!
for i in {1..150}; do
 kill -0 "$server" "$sam"
 if curl -sf --max-time 2 "$RUA9B_SAM3_URL/health" |grep -q 'true'; then touch "$v/ready$r"; break; fi
 sleep 2
done
test -f "$v/ready$r"
while [ ! -f "$v/stop" ]; do kill -0 "$server" "$sam"; sleep 4; done
