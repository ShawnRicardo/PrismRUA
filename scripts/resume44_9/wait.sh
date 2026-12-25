#!/bin/bash
set -eo pipefail
umask 077
o=$1; w=$2; r=$3; u=$(dirname "$0")
check(){
python3 - "$1" "$2" <<'PY'
import json,sys,pathlib,zipfile
p=pathlib.Path(sys.argv[1]); n=int(sys.argv[2])
a=p/'actor'
assert json.loads((a/'fsdp_config.json').read_text())['world_size']==n
for k in ('model','optim','extra_state'):
 for i in range(n if k=='extra_state' else 8):
  f=a/f'{k}_world_size_{n}_rank_{i}.pt'
  with zipfile.ZipFile(f) as z:
   assert z.namelist(),f
for f in ['data.pt','initial_state_sampling.json','transfer_queue/controller_state.pkl','transfer_queue/metadata.json']:
 assert (p/f).stat().st_size>0,f
print('checkpoint structure verified',p)
PY
}
if [[ $r == test ]]; then check "$o" "$w"; exit; fi
test -s "$w/validated"; test ! -e "$w/launch-settings.json"
mkdir "$w/waiter-$r"
echo $$ > "$w/waiter-$r/pid"
status=result; n=16
if [[ $r == single ]]; then status=exit-status; n=8; fi
echo "Waiting for successful step 30 $o $(date)"
until test -s "$o/$status"; do sleep 30; done
[[ $(cat "$o/$status") == 0 ]] || { echo 'prior job failed'; exit 1; }
sleep 40
check "$o/ckpt/global_step_30" "$n"
echo "Validated $(date)"
if [[ $r == single ]]; then
 trap 'echo $? > "$w/exit-status"' EXIT
 bash "$u/full.sh" "$w" train >"$w/outer.log" 2>&1
 exit
fi
until_file(){
 for i in {1..180}; do
  test ! -e "$w/stop" || return 1
  test ! -e "$w/failed" || return 1
  test ! -f "$1" || return 0
  sleep 5
 done
 return 1
}
trap 's=$?; if ((s)); then touch "$w/failed" "$w/stop"; fi' EXIT
if [[ $r == 1 ]]; then until_file "$w/ready0"; fi
bash "$u/node.sh" "$w" "$r" >"$w/noder$r.log" 2>&1 &
node=$!
if [[ $r == 0 ]]; then
 until_file "$w/ready1"
 bash "$u/run.sh" "$w" >"$w/outer.log" 2>&1
else
 until_file "$w/launch-settings.json"
fi
wait "$node"
