#!/bin/bash
source "$(dirname "$0")/config" "$1"
v=$1
export RAY_TMPDIR="$CLUSTER_TMP"
test ! -e "$v/launch-settings.json"
test ! -e "$v/stop"
for i in {1..80}; do
 if test -f "$v/ready0" && test -f "$v/ready1"; then break; fi
 sleep 3
done
test -f "$v/ready0" && test -f "$v/ready1" || exit 2
python -u - <<'PY'
import ray,os,time,json,pathlib
v=pathlib.Path(os.environ['RUA9B_RUN_DIR'])
ray.init(address=os.environ["RAY_ADDRESS"])
for i in range(40):
 nodes={x["NodeManagerAddress"]:x["Resources"] for x in ray.nodes() if x["Alive"]}
 if len(nodes)==2:break
 time.sleep(2)
print(nodes)
assert set(nodes)=={'192.0.2.1','192.0.2.2'}
for ip,n in nodes.items():
 assert n['GPU']==n['trainer']==8 and n['libero']==32 and n['CPU']==96
ray.shutdown()
(v/'cluster-ok').write_text(json.dumps(nodes))
PY
trap 'echo $? > "$v/result"; touch "$v/stop"' EXIT
python -u "$D/launch.py" train
python "$D/grpo_9b_status.py" "$v" --require-smoke
