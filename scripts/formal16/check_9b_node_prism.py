"""Smoke the exact actor CUDA imports and the native LIBERO renderer before Ray."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time

KERNEL_PROBE = """
import json
import os
import torch
from flash_attn import flash_attn_func
from transformers.models.qwen3_5.modeling_qwen3_5 import causal_conv1d_fn, chunk_gated_delta_rule

count = int(os.environ["RUA9B_GPU_COUNT"])
assert torch.cuda.device_count() == count
assert chunk_gated_delta_rule is not None, 'Qwen3.5 cannot import FLA'
for i in range(count):
    torch.cuda.set_device(i)
    assert torch.cuda.get_device_capability(i) == (8, 9)
    def tensor(shape, scale=1.0):
        return (torch.randn(shape, device='cuda', dtype=torch.bfloat16) * scale).requires_grad_()
    q = tensor((1, 128, 16, 256), .1)
    k, v = [tensor((1, 128, 4, 256), .1) for _ in range(2)]
    out = flash_attn_func(q, k, v, causal=True)
    out.float().square().mean().backward()
    assert torch.isfinite(out).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0 for x in (q,k,v))
    q, k, v = [tensor((1, 128, 32, 128), .1) for _ in range(3)]
    g = (-torch.rand((1, 128, 32), device='cuda')).requires_grad_()
    beta = torch.full_like(g, .5, requires_grad=True)
    out, _ = chunk_gated_delta_rule(
        q, k, v, g=g, beta=beta, initial_state=None,
        output_final_state=False, use_qk_l2norm_in_kernel=True,
    )
    out.float().square().mean().backward()
    torch.cuda.synchronize(i)
    assert torch.isfinite(out).all()
    assert all(x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().max() > 0
               for x in (q,k,v,g,beta))
    print(json.dumps({'logical_gpu':i, 'device':torch.cuda.get_device_name(i), 'cc':'8.9',
                      'fa2_bf16_h256_fwd_bwd':'passed','fla_gdn_bf16_fwd_bwd':'passed',
                      'causal_conv1d_extension':causal_conv1d_fn is not None}), flush=True)
"""


def render_probe():
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from runtime_env import harness_process

    harness_process()
    import numpy as np
    from rua_harness.benches.libero.session import LiberoSession
    from rua_harness.runtime.episode import Settings
    from rua_harness.runtime.records import Records

    rows = []
    for suite in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        task = suite + "_t0"
        with tempfile.TemporaryDirectory(prefix="rua9b-render-", dir="/tmp") as tmp:
            session = LiberoSession(
                {"task_name": task, "eval_seed": 0}, python=os.environ["RUA_HARNESS_LIBERO_PYTHON"],
                env_file=os.environ["RUA_HARNESS_LIBERO_ENV"], embodiment="panda", profile="libero",
            )
            records = Records(Path(tmp), session.info)
            try:
                session.open(Settings(sam3_url=""), records, lambda *_: None)
                initial = dict(session.start_pictures())
                reply = session.server.call("wait", n=1)
                assert reply["result"]["steps"] == 1, reply["result"]
                observation = session.server.call("observe", cams=["agentview", "wrist"])["obs"]
                assert observation["step"] == 1, observation["step"]
                images = observation["images"]
                assert set(initial) == set(images) == {"agentview", "wrist"}
                for camera, frame in initial.items():
                    assert frame.shape == (512, 512, 3) and np.ptp(frame) > 0, camera
                for camera, frame in images.items():
                    assert frame.shape == (512, 512, 3) and np.ptp(frame) > 0, camera
                rows.append({"task": task, "trial": 0, "steps": 1, "cameras": sorted(images),
                             "post_step_sha256": {cam: hashlib.sha256(frame.tobytes()).hexdigest()
                                                  for cam, frame in images.items()}})
            finally:
                session.close()
                records.close()
    print(json.dumps({"libc": platform.libc_ver(), "mesa": os.environ["LIBERO_MESA_DIR"], "checks": rows}))


def probe(command, env, log_path, timeout):
    with log_path.open("w") as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=timeout)
    if result.returncode:
        raise RuntimeError(f"preflight failed, see {log_path}")
    return [json.loads(line) for line in log_path.read_text().splitlines() if line.startswith("{")]


def memory_limits():
    paths = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")
    limits = [Path(p).read_text().strip() for p in paths if Path(p).is_file()]
    host_kib = next(int(line.split()[1]) for line in Path("/proc/meminfo").read_text().splitlines()
                    if line.startswith("MemTotal:"))
    return {"host_memory_kib": host_kib, "cgroup_memory_limits_bytes": limits}


def check_node(run, devices):
    started = time.monotonic()
    cpus = len(os.sched_getaffinity(0))
    cpu_max = Path("/sys/fs/cgroup/cpu.max")
    cpu_quota = cpu_max.read_text().strip() if cpu_max.is_file() else None
    info = {"host": platform.node(), "visible_devices": devices, "available_cpu_affinity": cpus,
            "cpu_quota": cpu_quota, **memory_limits()}
    raw = subprocess.check_output(
        ["nvidia-smi", "--id="+devices, "--query-gpu=index,name,memory.total,memory.free,utilization.gpu",
         "--format=csv,noheader,nounits"], text=True
    ).splitlines()
    info["gpu"] = [dict(zip(("index", "name", "total_mib", "free_mib", "util_pct"),
                           [part.strip() for part in line.split(",")], strict=True)) for line in raw]
    count = int(os.environ["RUA9B_GPU_COUNT"])
    assert len(info["gpu"]) == count and all("L20" in g["name"] and int(g["total_mib"]) >= 45000
                                        for g in info["gpu"]), info["gpu"]
    print(json.dumps(info), flush=True)
    python = str(Path(os.environ["VERL_ENV"]) / "bin/python")
    info["kernels"] = probe([python, "-c", KERNEL_PROBE], os.environ, run/"preflight-kernels.log", 240)
    assert len(info["kernels"]) == count
    info["render"] = probe([sys.executable, __file__, "--render"], os.environ,
                           run/"preflight-render.log", 300)[-1]
    info["preflight_seconds"] = time.monotonic() - started
    (run/"node-preflight.json").write_text(json.dumps(info, indent=2)+"\n")
    print(f"CUDA and four LIBERO render probes passed: {run}/node-preflight.json", flush=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["--render"]:
        render_probe()
    else:
        p = argparse.ArgumentParser()
        p.add_argument("run", type=Path)
        p.add_argument("--devices", required=True)
        args = p.parse_args()
        check_node(args.run, args.devices)
