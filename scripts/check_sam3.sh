#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
gpu=${RUA_CHECK_GPU:-$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits | awk -F', *' '$3>=8000 {print $1,$2,$3}' | sort -k2,2n -k3,3nr | awk 'NR==1{print $1}')}
: "${gpu:?need 8 GiB available for the SAM3 smoke test}"
port=$(python3 -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1]); s.close()')
service="$RUA_HARNESS_ROOT/scripts/sam3_service.sh"
trap 'bash "$service" stop "$port" || true' EXIT
bash "$service" start "$gpu" "$port"
"$RUA_HARNESS_PYTHON" - "$port" <<'PY'
import base64, io, json, sys, os
from pathlib import Path
from urllib.request import Request, build_opener, ProxyHandler
from PIL import Image, ImageDraw
base = f"http://127.0.0.1:{sys.argv[1]}"
client = build_opener(ProxyHandler({}))
def req(url, data=None):
    body = None if data is None else json.dumps(data).encode()
    with client.open(Request(base+url,data=body,headers={"Content-Type":"application/json"}),timeout=120) as r:
        return json.load(r)
health=req('/health')
im=Image.new('RGB',(160,160),'white')
ImageDraw.Draw(im).rectangle((48,48,112,112),fill='red')
buf=io.BytesIO()
im.save(buf,format='PNG')
scene=req('/image',{"png_b64":base64.b64encode(buf.getvalue()).decode()})
res=req('/segment',{"image_id":scene["image_id"],"text":"red square","max_masks":1})
assert health.get("ok") and isinstance(res["masks"], list)
report={"gpu":health.get("gpu"),"encoded":[scene["h"],scene["w"]],"mask_count":len(res["masks"])}
path=Path(os.environ["WORK_DIR"])/"runs/smoke/sam3.json"
path.parent.mkdir(parents=True,exist_ok=True)
path.write_text(json.dumps(report,indent=2)+"\n")
print(report)
PY
