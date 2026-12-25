#!/bin/bash
set -euo pipefail
umask 077
D=/srv/team
R=$D/runs/1216/robolab9-step44
F=$D/code/1216/PrismRUA/Fast-RUA
export WORK_DIR=$D/envs/1216/robolab9 VERL_ENV=$D/envs/1216/verl
W=$WORK_DIR
export MODEL=$D/weights/1216/Fast-RUA-9B-RL-step44 MODEL_FILE=$F/examples/models/qwen3_5_9b/qwen3_5_9b.sh
export GPU=l20 EVAL_STEP=44 OMNI_KIT_ACCEPT_EULA=YES
export ROLLOUT_NNODES=1 SIM_NNODES=1 RUA9B_GPU_COUNT=1 ROLLOUT_GPUS_PER_NODE=1 ROBOLAB_GPUS_PER_NODE=1 ROBOLAB_APPS_PER_GPU=1 TP=1 N=1 SESSIONS_PER_REPLICA=1
export LOCAL_DIR=/var/tmp/ubuntu/rb944g PORT=27447 NUM_CPUS=96 OBJECT_STORE_GB=8
export RAY_ADDRESS=127.0.0.1:$PORT RAY_TMPDIR=$LOCAL_DIR/ray
export RAY_AUTH_MODE=token RAY_AUTH_TOKEN_PATH=$LOCAL_DIR/auth
export MAX_PROMPT=4096 MAX_RESPONSE=28672
cd "$R"
exec 9>queue.lock
flock -n 9 || exit 1
test ! -e full && test ! -e smoke
echo "$(date -Is) waiting for runtime and assets"
until test -x "$W/envs/robolab/bin/python" && test -s "$W/robolab_runtime/omni_config/omniverse.toml" && test -d "$W/robolab_runtime/host/lib" && test "$(tail -1 cache.log)" = 0; do sleep 90; done
(cd "$W/robolab_runtime/omni_content"; sha256sum --quiet -c "$F/scripts/install/sim/robolab/remote_assets.sha256")
"$W/envs/robolab/bin/python" -c 'import importlib.util as u;assert u.find_spec("isaacsim") and u.find_spec("robolab")'
test -s "$MODEL/model.safetensors"
mkdir -m700 "$LOCAL_DIR"
openssl rand -hex 32 >"$RAY_AUTH_TOKEN_PATH"
sed -e '16cROOT=$F' -e '118d' -e 's/^GPU_N=.*/GPU_N=2/' "$F/scripts/start_ray_node.sh" > config/ray.sh
sed -i "s|^  export ROBOLAB_HOST_LIB_DIR=.*|  export ROBOLAB_HOST_LIB_DIR=/srv/team/envs/1216/robolab9/jammy/usr/lib/x86_64-linux-gnu|" config/ray.sh
export F
until nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv,noheader,nounits | awk -F, '$1==0||$1==1 {if ($2<100 && $3==0) n++} END{exit n!=2}'; do sleep 90; done
export CUDA_VISIBLE_DEVICES=0,1
echo "$(date -Is) starting private Ray"
env -u RAY_ADDRESS bash config/ray.sh rollout_robolab >logs/ray.log 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
for i in {1..60}; do kill -0 "$pid"; if "$VERL_ENV/bin/ray" status --address="$RAY_ADDRESS" >logs/status.log 2>&1 && grep -q robolab logs/status.log; then break; fi; sleep 5; done
grep -q robolab logs/status.log
for mode in smoke full; do
 export RUN=$R/$mode EPISODES=$R/config/$mode.json
 echo "$(date -Is) starting $mode"
 bash "$F/examples/eval/eval_robolab.sh" transfer_queue.backend.SimpleStorage.num_data_storage_units=4 run_sizes.seqs_per_agent_worker=2 actor_rollout_ref.rollout.standalone_gpu_memory_utilization=0.88 >"logs/$mode.log" 2>&1
 test -s "$RUN/val_dumps/eval_44_summary.json"
 test "$(wc -l < "$RUN/val_dumps/eval_44.jsonl")" -eq "$(python3 -c 'import json,sys;print(len(json.load(open(sys.argv[1]))["env"]["task"]))' "$EPISODES")"
done
echo "$(date -Is) complete"
