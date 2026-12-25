#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$FAST_RUA_ROOT/scripts/gpu_process_variables.sh" "$VERL_ENV"
gpu=${RUA_CHECK_GPU:-$(nvidia-smi --query-gpu=index,utilization.gpu,memory.free --format=csv,noheader,nounits | awk -F', *' '$3>=2200 {print $1,$2,$3}' | sort -k2,2n -k3,3nr | awk 'NR==1{print $1}')}
: "${gpu:?need a GPU for the kernel check}"
export CUDA_VISIBLE_DEVICES="$gpu"
"$VERL_ENV/bin/python" - <<'PY'
import json
import os
from importlib import metadata
from pathlib import Path

import torch
from flash_attn import flash_attn_func
import lmcache.cuda_ops

torch.manual_seed(7)
q, k, v = [torch.randn(1, 16, 2, 64, device="cuda", dtype=torch.bfloat16) for _ in range(3)]
actual = flash_attn_func(q, k, v).float()
q, k, v = [x.float().transpose(1, 2) for x in (q, k, v)]
weights = ((q @ k.transpose(-1, -2)) / q.size(-1)**0.5).softmax(-1)
reference = (weights @ v).transpose(1, 2)
torch.testing.assert_close(actual, reference, atol=0.025, rtol=0.02)
report = {name: metadata.version(name) for name in ("torch", "flash-attn", "lmcache")}
report.update(device=torch.cuda.get_device_name(), shape=list(actual.shape),
              max_abs_error=(actual - reference).abs().max().item())
out = Path(os.environ["WORK_DIR"]) / "runs/smoke/rl-kernels.json"
out.write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
PY
