#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
out="$WORK_DIR/runs/smoke"
mkdir -p "$out"
gpu=${RUA_CHECK_GPU:-$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits | awk -F', *' '$3>=8000 {print $1,$2,$3}' | sort -k2,2n -k3,3nr | awk 'NR==1{print $1}')}
: "${gpu:?need 8 GiB available for SAM3}"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
service="$RUA_HARNESS_ROOT/scripts/sam3_service.sh"
trap 'bash "$service" stop "$port" || true' EXIT
bash "$service" start "$gpu" "$port"
export RUA_HARNESS_SAM3_URL="http://127.0.0.1:$port"
script="$out/check_perception.py"
summary="$out/episode-summary.jsonl"
turns=3
if [[ "${1:-}" == POLICY ]]; then
  script="$out/check_policy_cell.py"
  summary="$out/policy-episode-summary.jsonl"
  turns=2
  "$RUA_HARNESS_PYTHON" - "$out/policy.json" "$script" <<'CELL'
import json, sys
from pathlib import Path
reply = json.loads(Path(sys.argv[1]).read_text())
assert reply["tool"] == "python" and reply["code"].strip()
Path(sys.argv[2]).write_text(reply["code"].strip() + "\n")
CELL
else
  case "${1:-BASKET}" in
    BASKET) cell='print("mask_count", len(robot.find("agentview", "basket")))' ;;
    STATE) cell='print(robot.state().gripper)' ;;
    WRIST) cell='print(robot.image("wrist").shape)' ;;
    *) echo 'Expected BASKET, STATE or WRIST' >&2; exit 2 ;;
  esac
  printf '%s\n' 'print(robot.state())' '# %%' "$cell" > "$script"
fi
"$RUA_HARNESS_PYTHON" -m rua_harness.benches.run --bench libero --task libero_10_t0 --seed 0 --out "$out/harness" --set "script=$script" --set "sam3_url=$RUA_HARNESS_SAM3_URL" | tee "$summary"
"$RUA_HARNESS_PYTHON" - "$summary" "$turns" <<'CHECK'
import json, sys
from pathlib import Path
summary = json.loads(Path(sys.argv[1]).read_text().splitlines()[-1])
record = Path(summary["record"])
cells = [json.loads(line) for line in (record / "cells.jsonl").read_text().splitlines()]
assert len(cells) == int(sys.argv[2]) - 1 and all(not cell["error"] for cell in cells), cells
assert summary["errors"] == [] and summary["turns"] == int(sys.argv[2]) and summary["end"] == "finish", summary
CHECK
