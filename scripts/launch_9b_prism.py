"""Run the upstream Hydra entrypoint on a private single-node Ray instance."""
import argparse
import json
import os
import shlex
import socket
import subprocess
import sys
import tempfile
import time
from collections import deque
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from urllib.request import ProxyHandler, build_opener
from uuid import uuid4

project = Path(os.environ["RUA_PROJECT"])
root = Path(os.environ["FAST_RUA_ROOT"])
work = Path(os.environ["WORK_DIR"])
scripts = project / "scripts"
env = os.environ.copy()
p = argparse.ArgumentParser()
p.add_argument("mode", choices=["pilot", "suite", "train"])
mode = p.add_mutually_exclusive_group()
mode.add_argument("--compose", action="store_true")
mode.add_argument("--preflight", action="store_true")
p.add_argument("--override", action="append", default=[], help="additional Hydra override")
args = p.parse_args()
train = args.mode == "train"
estimator = env.get("PRISM_ESTIMATOR", "prism") if train else "grpo"
prism_profile = env.get("PRISM_PROFILE", "core")
if estimator not in {"prism", "grpo"} or prism_profile not in {"core", "ppo", "plus"}:
    p.error("PRISM_ESTIMATOR must be prism or grpo; PRISM_PROFILE must be core, ppo, or plus")
if estimator == "grpo" and prism_profile == "plus":
    p.error("The plus profile uses PRISM response-budget masking")
env["PRISM_ESTIMATOR"] = estimator
gpu = env.get("GPU", "a800" if train else "l20")
if train and gpu != "a800":
    p.error("the training recipe targets A800s")
if not train and gpu != "l20":
    p.error("this evaluation launcher targets one L20 policy GPU")

output = work / "runs/eval_9b_sft_libero10"
phase = args.mode
split = env.get("RUA9B_SPLIT", "libero_all") if train else "baseline"
all_suites = split == "libero_all"
gpu_count = int(env.get("RUA9B_GPU_COUNT", "4")) if train else 1
if train and (gpu_count not in (4, 8) or (gpu_count == 8 and not all_suites)):
    p.error("RUA9B_GPU_COUNT supports 4 or 8, with 8 requiring the four-suite split")
env["RUA9B_GPU_COUNT"] = str(gpu_count)
if (train and split not in ("libero_all", "libero_10")) or (not train and split != "baseline"):
    p.error("invalid RUA9B_SPLIT")
default_batch = "4" if train else "1"
default_n = "8" if train else "1"
default_tp = "2" if train else "1"
batch = (env.get("BATCH") or default_batch) if train else default_batch
rollout_n = (env.get("N") or default_n) if train else default_n
tp = (env.get("TP") or default_tp) if train else default_tp

run = work / "runs/grpo_9b_a800_prism" if train else output / phase
if split != "baseline":
    run = run / split
if all_suites:
    run = work / ("runs/rl_9b_libero_all_a800_8gpu_prism" if gpu_count == 8 else "runs/rl_9b_libero_all_a800_prism")
requested_run = env.get("RUA9B_RUN_DIR") if train else None
if requested_run:
    run = Path(requested_run)
    if not run.resolve().is_relative_to((work / "runs").resolve()):
        p.error("RUA9B_RUN_DIR must be inside WORK_DIR/runs")
elif all_suites and not (args.compose or args.preflight):
    profile = f"g{gpu_count}_bs{int(batch)}_n{int(rollout_n)}_tp{int(tp)}"
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    run = run / profile / f"{stamp}-{uuid4().hex[:8]}"
    run.mkdir(parents=True)
config_dir = (run if all_suites else output) / "configs"
config_dir.mkdir(parents=True, exist_ok=True)
run.mkdir(parents=True, exist_ok=True)
if args.preflight and not train:
    p.error("--preflight is only supported for A800 training")

def save_config(path, data):
    if path.exists() and path.read_bytes() == data:
        return
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        stream.write(data)
    Path(stream.name).chmod(0o644)
    Path(stream.name).replace(path)

def episode_file(name, products):
    path = config_dir / (name + ".json")
    data = {"env_class":"fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv", "data_source":"suite", "env":products}
    save_config(path,(json.dumps(data, indent=2) + "\n").encode())
    return path

def product(tasks, trials):
    return {"suite":["libero_10"], "task_id":tasks, "trial_id":trials}

if train and split == "libero_all":
    source_configs = root / "src/fast_rua/envs/rua_harness/configs"
    training = config_dir / "libero_all_train.json"
    validation = config_dir / "libero_all_val.json"
    for dataset in (training, validation):
        save_config(dataset, (source_configs / dataset.name).read_bytes())
elif train:
    training = episode_file("libero_10_train", product("0-9","0-49"))
    validation = episode_file("libero_10_val", product("0-9","40-49"))
else:
    pilot = episode_file("pilot", product([0],[40]))
    suite = episode_file("remaining_29", [product([0],[41,42]), product("1-9","40-42")])
    validation = episode_file("validation_100", product("0-9","40-49"))

tool_file = config_dir / "libero_native_prism.yaml"
source_tool = root / "src/fast_rua/envs/rua_harness/configs/tool_config_libero_gso_concise_prompt.yaml"
tool_text = source_tool.read_text()
if estimator == "prism":
    original_env = "fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv"
    prism_env = "fast_rua.envs.rua_harness.libero_gso_prism.LiberoGsoEnvPrism"
    tool_text = tool_text.replace(original_env, prism_env)

    def prism_dataset(path, collect):
        spec = json.loads(path.read_text())
        if spec["env_class"] != original_env:
            raise ValueError("PRISM telemetry requires the native LIBERO environment")
        spec["env_class"] = prism_env
        if not collect:
            products = spec["env"] if isinstance(spec["env"], list) else [spec["env"]]
            for product in products:
                product["prism_collect"] = [False]
        target = path.with_stem(path.stem + "_prism")
        save_config(target, (json.dumps(spec, indent=2) + "\n").encode())
        return target

    training = prism_dataset(training, True)
    validation = prism_dataset(validation, False)
save_config(tool_file, tool_text.encode())
recipe = root / "examples/models/qwen3_5_9b/qwen3_5_9b.sh"
slots = 8 if train else (1 if phase == "pilot" else 2)
training_overrides = {
    name: env[name] for name in (
        "SESSIONS_PER_REPLICA", "RUA_HARNESS_SERVER_N",
        "ROLLOUT_GPU_MEMORY_UTILIZATION", "INITIAL_STATE_SAMPLING", "STEPS",
        "MAX_PROMPT", "MAX_RESPONSE", "SAVE_FREQ", "SP", "FSDP", "ACTOR_DYNAMIC_BSZ",
    ) if train and env.get(name)
}
runtime = work/"envs/9b-runtime"
env.update(
    RUA_HARNESS_PYTHON=str(runtime/"harness/bin/python"), RUA_HARNESS_LIBERO_PYTHON=str(runtime/"bench-libero/bin/python"),
    RUA_HARNESS_LIBERO_ENV=str(runtime/"libero-env.sh"), SAM3_PYTHON=str(runtime/"sam3/bin/python"),
    GPU=gpu, MODEL=str(work / "models/Fast-RUA-9B-SFT"), MODEL_FILE=str(recipe), FAST_RUA_MODEL_RECIPE=str(recipe),
    VERL_ENV=env.get("RUA9B_VERL_ENV", env["VERL_ENV"]), RUA_HARNESS_BENCH="libero",
    EPISODES=str(training if train else pilot if phase=="pilot" else suite), VAL_EPISODES=str(validation),
    TOOL_CONFIG=str(tool_file), RUA_HARNESS_SERVER_N=str(slots), SESSIONS_PER_REPLICA=str(4 if train else slots),
    TRAINER_NNODES="1", ROLLOUT_NNODES="0" if train else "1", BATCH=batch, N=rollout_n,
    INITIAL_STATE_SAMPLING="false", MAX_PROMPT="12288", MAX_RESPONSE="20480" if train else "53248",
    RUN=str(run), EVAL_STEP="0", RAY_ADDRESS="local", CUDA_DEVICE_ORDER="PCI_BUS_ID",
    TP=tp, ROLLOUT_GPU_MEMORY_UTILIZATION="0.55" if train else "0.68",
    RUA_HARNESS_SAM3_URL=env.get("RUA9B_SAM3_URL","http://127.0.0.1:18300"))
env.update(training_overrides)
slots = int(env["RUA_HARNESS_SERVER_N"])
ray_cpus = int(env.get("RUA9B_RAY_CPUS", max(32, slots * 2) if train else 16))
if train and slots < int(env["N"]):
    p.error("RUA_HARNESS_SERVER_N must fit one complete group")
if all_suites:
    env["LIBERO_MESA_DIR"] = env.get("RUA9B_MESA_DIR", str(work / "envs/mesa-a800-egl"))
    env.setdefault("VLLM_GDN_DECODE_KERNEL", "triton")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
entry = root / "rl/scripts" / ("run_rl_libero_prism.sh" if train else "eval_libero.sh")
# The simulator reads env_file through its own Python process. Avoid the unused paths
# under envs/libero from the generic recipe; keep the actual installed LIBERO paths.
ray_env = "++ray_kwargs.ray_init.runtime_env.env_vars."
flags = [
    "run_sizes.seqs_per_session=1", "run_sizes.seqs_per_agent_worker=1",
    "transfer_queue.backend.SimpleStorage.num_data_storage_units="+str(gpu_count),
    ray_env+"LIBERO_PYTHON="+env["RUA_HARNESS_LIBERO_PYTHON"],
    ray_env+"LIBERO_CONFIG_PATH="+str(work / "datasets/libero-pro/config"),
    "++ray_kwargs.ray_init.address=local", "++ray_kwargs.ray_init.include_dashboard=false",
    "++ray_kwargs.ray_init.num_cpus="+str(ray_cpus),
    "++ray_kwargs.ray_init.num_gpus="+str(gpu_count),
    "++ray_kwargs.ray_init.resources="+(f"{{trainer:{gpu_count},libero:{slots}}}" if train else "{rollout:1,libero:"+str(slots)+"}"),
    "++ray_kwargs.ray_init.object_store_memory=4294967296",
    "++ray_kwargs.ray_init.object_spilling_directory="+str(work/"tmp/ray-9b-spill"),
    "actor_rollout_ref.rollout.gpu_memory_utilization="+env["ROLLOUT_GPU_MEMORY_UTILIZATION"],
]
if train:
    flags.append(f"algorithm.adv_estimator={estimator}")
if estimator == "prism":
    flags.append("actor_rollout_ref.rollout.agent.agent_loop_config_path="
                 + str(root / "src/fast_rua/agent_loop/config_prism.yaml"))
if train and prism_profile in {"ppo", "plus"}:
    flags.extend([
        "algorithm.rollout_correction=null",
        "actor_rollout_ref.actor.policy_loss.rollout_correction=null",
        "actor_rollout_ref.actor.policy_loss.loss_mode=vanilla",
        "actor_rollout_ref.actor.clip_ratio_low=0.20",
        "actor_rollout_ref.actor.clip_ratio_high=" + ("0.28" if prism_profile == "plus" else "0.20"),
        # Disable vanilla's dual clip above its exp(20) numerical guard.
        "actor_rollout_ref.actor.clip_ratio_c=10000000000.0",
        "actor_rollout_ref.rollout.topk_log_probs=0",
    ])
if train and prism_profile == "plus":
    flags.extend(["prism.const_length_norm=4096",
                  "actor_rollout_ref.actor.loss_agg_mode=seq-mean-token-sum-norm",
                  "actor_rollout_ref.actor.loss_scale_factor=4096"])
if all_suites:
    flags.extend(ray_env+name+"="+repr(env[name]) for name in ("VLLM_GDN_DECODE_KERNEL", "VLLM_USE_FLASHINFER_SAMPLER"))
    flags.append(ray_env+"RUA9B_TRAIN_TELEMETRY='1'")
    flags.append("actor_rollout_ref.actor.use_dynamic_bsz=" + env.get("ACTOR_DYNAMIC_BSZ", "true"))
if train:
    flags.extend(["trainer.v1.trainer_mode=colocate_async","actor_rollout_ref.hybrid_engine=true",
                  "actor_rollout_ref.rollout.enable_sleep_mode=true","actor_rollout_ref.rollout.free_cache_engine=true"])
else:
    flags.append("data.shuffle=false")
flags.extend(args.override)

def write_settings(**extra):
    settings = {k:env.get(k) for k in ("GPU","MODEL","VERL_ENV","TP","N","BATCH","MAX_PROMPT",
                "MAX_RESPONSE","EPISODES","VAL_EPISODES","RUA_HARNESS_SERVER_N","ROLLOUT_GPU_MEMORY_UTILIZATION",
                "SESSIONS_PER_REPLICA","INITIAL_STATE_SAMPLING","STEPS","SAVE_FREQ","SP","FSDP","LIBERO_MESA_DIR",
                "ACTOR_DYNAMIC_BSZ")}
    settings.update(split=split, ray_cpus=ray_cpus, gpu_count=gpu_count, run_dir=str(run), estimator=estimator, prism_profile=prism_profile)
    if all_suites:
        settings.update(jit_cache_dir=env["LOCAL_DIR"], triton_cache_dir=env["TRITON_CACHE_DIR"])
    filename = "compose-settings.json" if args.compose else (
        "preflight-settings.json" if args.preflight else "launch-settings.json"
    )
    save_config(run / filename, (json.dumps({**settings, **extra}, indent=2) + "\n").encode())

def stop_service(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

def start_sam(stack, sam_id):
    client = build_opener(ProxyHandler({}))
    if "RUA9B_SAM3_URL" not in env:
        with socket.socket() as sock:
            sock.bind(("127.0.0.1",0))
            port = sock.getsockname()[1]
        env["RUA_HARNESS_SAM3_URL"] = f"http://127.0.0.1:{port}"
        stream = stack.enter_context((run / "sam3.log").open("a"))
        proc = subprocess.Popen([env["SAM3_PYTHON"], str(root/"harness/services/sam3_server.py"),
                                 "--port",str(port),"--checkpoint",env["SAM3_CHECKPOINT_PATH"]],
                                env={**env,"CUDA_VISIBLE_DEVICES":sam_id}, stdout=stream, stderr=subprocess.STDOUT)
        stack.callback(stop_service, proc)
    else:
        proc = None
    for _ in range(150):
        if proc is not None and proc.poll() is not None:
            raise RuntimeError("SAM3 exited; see "+str(run/"sam3.log"))
        try:
            with client.open(env["RUA_HARNESS_SAM3_URL"].rstrip("/")+"/health", timeout=2) as response:
                if json.load(response)["ok"]:
                    return
        except OSError:
            if proc is None: raise
        time.sleep(2)
    raise RuntimeError("SAM3 health check timed out")

with ExitStack() as stack:
    if all_suites:
        # Preflight and Ray workers share only this job's node-local JIT caches.
        cache_root = Path("/tmp/rua9b-compose-jit" if args.compose else stack.enter_context(
            tempfile.TemporaryDirectory(prefix="rua9b-jit-", dir="/tmp")
        ))
        cache_paths = {
            "LOCAL_DIR": cache_root,
            "TRITON_CACHE_DIR": cache_root / "triton",
            "VLLM_CACHE_ROOT": cache_root / "vllm",
            "TORCHINDUCTOR_CACHE_DIR": cache_root / "inductor",
            "TORCH_EXTENSIONS_DIR": cache_root / "torch_extensions",
            "CUDA_CACHE_PATH": cache_root / "cuda",
            "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": cache_root / "fa4_cute",
            "FLASHINFER_WORKSPACE_BASE": cache_root / "flashinfer",
        }
        for name, path in cache_paths.items():
            if not args.compose:
                path.mkdir(exist_ok=True)
            env[name] = str(path)
            flags.append(ray_env + name + "=" + repr(env[name]))
    if train and not (args.compose or args.preflight):
        print(f"Run directory: {run}", flush=True)
        if all_suites:
            print(f"Local JIT caches: {env['LOCAL_DIR']}", flush=True)
        # Older cloud Git versions require a global config for the shared checkout.
        checkout = (root / "3rdparty/verl/src").resolve()
        if checkout.stat().st_uid != os.geteuid():
            git_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="rua9b-git-", dir="/tmp"))
            git_config = str(Path(git_dir) / "config")
            subprocess.run(["git", "config", "--file", git_config, "--add", "safe.directory", str(checkout)],
                           check=True)
            env["GIT_CONFIG_GLOBAL"] = git_config
    write_settings(stage="compose" if args.compose else "checking_gpu")
    if not args.compose:
        if phase == "suite":
            subprocess.run([sys.executable, str(scripts/"analyze_trajectories.py"), str(output), "--require-pilot"],check=True)
        admission = [sys.executable,str(Path(__file__).resolve().with_name("gpu_9b.py")),"--gpu",gpu,"--log",str((run if all_suites else output)/"gpu-admission.jsonl")]
        if train: admission.extend(["--train", "--count", str(gpu_count)])
        if env.get("RUA9B_SEPARATE_SAM") == "1": admission.append("--require-split")
        if "RUA9B_SAM3_URL" in env: admission.append("--external-sam")
        selected = subprocess.run(admission, env=env, text=True, stdout=subprocess.PIPE)
        if selected.returncode:
            write_settings(stage="gpu_admission_blocked",exit_code=selected.returncode)
            sys.exit(selected.returncode)
        policy_ids, sam_id = selected.stdout.strip().split()
        env["CUDA_VISIBLE_DEVICES"] = policy_ids
        if train and (all_suites or args.preflight):
            print(f"Checking A800 CUDA kernels and LIBERO rendering. Logs: {run}/preflight-*.log", flush=True)
            subprocess.run([sys.executable, str(Path(__file__).resolve().with_name("check_9b_node.py")),
                            str(run), "--devices", policy_ids], env=env, check=True)
            if args.preflight:
                write_settings(stage="preflight_passed", policy_gpu=policy_ids)
                sys.exit(0)
        elif train:
            # Fail before starting Ray if the installed FA2 binary cannot launch on this GPU.
            probe = """import torch
from flash_attn import flash_attn_func
assert torch.cuda.device_count() == 4
for i in range(4):
    assert torch.cuda.get_device_capability(i) == (8,0)
    q = torch.ones((1,16,2,256), dtype=torch.bfloat16, device=f'cuda:{i}', requires_grad=True)
    out = flash_attn_func(q,q,q,causal=True)
    out.float().sum().backward()
    torch.cuda.synchronize(i)
    assert torch.isfinite(q.grad).all() and torch.allclose(out,q)
print('SM80 FA2 BF16 head_dim=256 forward and backward passed on 4 GPUs')
"""
            subprocess.run([str(Path(env["VERL_ENV"])/"bin/python"), "-c",probe],env=env,check=True)
        start_sam(stack,sam_id)
        write_settings(stage="launch",policy_gpu=policy_ids,sam_gpu=None if "RUA9B_SAM3_URL" in env else sam_id,
                       sam_url=env["RUA_HARNESS_SAM3_URL"])
    # The driver's private Ray session owns the workers. Short host-local paths are required for Unix sockets.
    ray_tmp = tempfile.mkdtemp(prefix="rua9b-",dir="/tmp") if not args.compose else "/tmp/rua9b-compose"
    env["RAY_TMPDIR"] = ray_tmp
    env["FAST_RUA_PROGRESS_RAY_SESSION"] = str(Path(ray_tmp)/"session_latest")
    flags.append("++ray_kwargs.ray_init._temp_dir="+ray_tmp)
    Path(work / "tmp/ray-9b-spill").mkdir(exist_ok=True)
    command = ["bash", str(entry), *flags]
    if args.compose:
        # Select the target registry through verl's explicit cross-device config switches.
        env.update(CUDA_VISIBLE_DEVICES="", VERL_ENGINE_DEVICE="cuda", VERL_ENGINE_VENDOR="nvidia")
        command_text=subprocess.check_output(command, env={**env,"DRY_RUN":"1"}, cwd=root,text=True).strip()
        (run/"upstream-command.sh").write_text(command_text+"\n")
        argv=shlex.split(command_text)
        if argv[:2]!=["python","-m"]: raise RuntimeError("unexpected upstream dry-run output")
        python=Path(env["VERL_ENV"])/"bin/python"
        with tempfile.NamedTemporaryFile(dir=run, suffix=".yaml") as out:
            subprocess.run([str(python),*argv[1:],"--cfg","job"],cwd=root,env=env,stdout=out,check=True)
            subprocess.run([str(python), str(Path(__file__).resolve().with_name("verify_9b_config_prism.py")),
                            out.name, phase], cwd=root, env=env, check=True)
            save_config(run/"hydra-job.yaml", Path(out.name).read_bytes())
    else:
        if all_suites:
            gpu_file = stack.enter_context((run/"gpu-samples.csv").open("a"))
            gpu_monitor = subprocess.Popen(
                ["nvidia-smi", "--id="+policy_ids,
                 "--query-gpu=timestamp,index,memory.used,memory.total,utilization.gpu",
                 "--format=csv,noheader,nounits", "--loop-ms=1000"], stdin=subprocess.DEVNULL, stdout=gpu_file, stderr=subprocess.STDOUT, env={**env, "TZ": "UTC"}
            )
            stack.callback(stop_service, gpu_monitor)
        print(f"Training logs: {run}/train.log", flush=True)
        with (run/"driver.log").open("a") as out:
            launch = dict(cwd=root, env={**env,"DRY_RUN":"0"}, stdout=out, stderr=subprocess.STDOUT)
            if all_suites:
                status = Path(__file__).resolve().with_name("grpo_9b_status_prism.py")
                with subprocess.Popen(command, **launch) as proc:
                    while True:
                        try:
                            returncode = proc.wait(timeout=45)
                        except subprocess.TimeoutExpired:
                            subprocess.run([sys.executable, str(status), str(run)],
                                           stdout=subprocess.DEVNULL, check=False)
                        else:
                            break
                subprocess.run([sys.executable, str(status), str(run)], check=False)
                if returncode:
                    print(f"Training exited with status {returncode}. See {run}/driver.log", file=sys.stderr)
                    with (run / "driver.log").open(errors="replace") as log:
                        errors = deque((line for line in log if "Error: " in line or "Stale file handle" in line),
                                       maxlen=8)
                    sys.stderr.writelines(errors)
                    sys.exit(returncode)
            else:
                subprocess.run(command, **launch, check=True)
