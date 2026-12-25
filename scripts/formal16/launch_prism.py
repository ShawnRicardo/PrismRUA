"""Compose or run the existing Fast-RUA PRISM trainer on a two-node L20 Ray cluster."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import shlex
import subprocess
import tempfile


def write(path, content):
    with tempfile.NamedTemporaryFile(dir=path.parent, mode="w", delete=False) as stream:
        stream.write(content)
    Path(stream.name).replace(path)


def write_json(path, data):
    write(path, json.dumps(data, indent=2) + "\n")


def prepare_libero(root, run, use_prism):
    original_env = "fast_rua.envs.rua_harness.libero_gso.LiberoGsoEnv"
    prism_env = "fast_rua.envs.rua_harness.libero_gso_prism.LiberoGsoEnvPrism"
    source = root / "src/fast_rua/envs/rua_harness/configs"
    target = run / "configs_prism"
    target.mkdir(exist_ok=True)
    episodes = {}
    for split in ("train", "val"):
        name = f"libero_all_{split}"
        data = json.loads((source / f"{name}.json").read_text())
        if data["env_class"] != original_env:
            raise ValueError(f"Unexpected environment class in {name}")
        if use_prism:
            data["env_class"] = prism_env
            if split == "val":
                products = data["env"] if isinstance(data["env"], list) else [data["env"]]
                for product in products:
                    product["prism_collect"] = [False]
        path = target / f"{name}_prism.json"
        write_json(path, data)
        episodes[split] = str(path)
    tool_config = target / "libero_native_prism.yaml"
    tools = (source / "tool_config_libero_gso_concise_prompt.yaml").read_text()
    write(tool_config, tools.replace(original_env, prism_env) if use_prism else tools)
    return episodes["train"], episodes["val"], str(tool_config)


def hydra_flags(env, root, estimator, profile):
    ray_env = "++ray_kwargs.ray_init.runtime_env.env_vars."
    loop_config = "config_prism.yaml" if estimator == "prism" else "config.yaml"
    flags = [
        f"algorithm.adv_estimator={estimator}",
        f"data.custom_cls.path={root / 'src/fast_rua/agent_loop/dataset.py'}",
        f"actor_rollout_ref.rollout.agent.agent_loop_config_path={root / 'src/fast_rua/agent_loop' / loop_config}",
        "run_sizes.seqs_per_session=1", "run_sizes.seqs_per_agent_worker=1",
        "transfer_queue.backend.SimpleStorage.num_data_storage_units=16",
        "++ray_kwargs.ray_init.address=" + env["RAY_ADDRESS"],
        "actor_rollout_ref.actor.ppo_max_token_len_per_gpu=16384",
        "actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu=16384",
        "actor_rollout_ref.rollout.gpu_memory_utilization=" + env["ROLLOUT_GPU_MEMORY_UTILIZATION"],
        "actor_rollout_ref.actor.use_dynamic_bsz=" + env["ACTOR_DYNAMIC_BSZ"],
        "trainer.max_actor_ckpt_to_keep=2",
        "trainer.v1.trainer_mode=colocate_async", "actor_rollout_ref.hybrid_engine=true",
        "actor_rollout_ref.rollout.enable_sleep_mode=true", "actor_rollout_ref.rollout.free_cache_engine=true",
    ]
    for name in (
        "LIBERO_PYTHON", "LIBERO_CONFIG_PATH", "VLLM_GDN_DECODE_KERNEL", "VLLM_USE_FLASHINFER_SAMPLER",
        "RUA9B_TRAIN_TELEMETRY", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
        "LOCAL_DIR", "TRITON_CACHE_DIR", "VLLM_CACHE_ROOT", "TORCHINDUCTOR_CACHE_DIR",
        "TORCH_EXTENSIONS_DIR", "CUDA_CACHE_PATH", "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR", "FLASHINFER_WORKSPACE_BASE",
    ):
        flags.append(ray_env + name + "=" + repr(env[name]))
    if profile != "core":
        raise ValueError("Only core is enabled for this run")
    flags.extend(["prism.const_length_norm=null", "prism.overlong_filtering=false",
                  "actor_rollout_ref.actor.loss_agg_mode=token-mean",
                  "actor_rollout_ref.actor.clip_ratio_low=0.20",
                  "actor_rollout_ref.actor.clip_ratio_high=0.20",
                  "trainer.resume_mode=disable"])
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("compose", "train"))
    parser.add_argument("--override", action="append", default=[], help="Additional Hydra override")
    args = parser.parse_args()
    env = os.environ.copy()
    root, work = Path(env["FAST_RUA_ROOT"]), Path(env["WORK_DIR"])
    run = Path(env["RUA9B_RUN_DIR"])
    here = Path(__file__).resolve().parent
    estimator, profile = env["PRISM_ESTIMATOR"], env["PRISM_PROFILE"]
    if estimator not in {"prism", "grpo"} or profile not in {"core", "ppo", "plus"}:
        parser.error("Expected PRISM_ESTIMATOR=grpo|prism and PRISM_PROFILE=core|ppo|plus")
    if estimator == "grpo" and profile == "plus":
        parser.error("PRISM+ requires the PRISM estimator for response-budget masking")
    run.mkdir(parents=True, exist_ok=True)
    recipe = here / "qwen3_5_9b_prism.sh"
    env.update(
        TRAINER_NNODES="2", ROLLOUT_NNODES="0", RUN=str(run),
        MODEL=str(work / "models/Fast-RUA-9B-SFT"), MODEL_FILE=str(recipe), FAST_RUA_MODEL_RECIPE=str(recipe),
        RUA_HARNESS_BENCH="libero", LIBERO_PYTHON=env["RUA_HARNESS_LIBERO_PYTHON"],
        RUA_HARNESS_SAM3_URL=env["RUA9B_SAM3_URL"],
        FAST_RUA_PROGRESS_RAY_SESSION=env["CLUSTER_TMP"] + "/session_latest", RUA9B_TRAIN_TELEMETRY="1",
    )
    env.setdefault("VLLM_GDN_DECODE_KERNEL", "triton")
    env.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    local = Path(env["LOCAL_DIR"])
    for var, path in {
        "TRITON_CACHE_DIR": "triton", "VLLM_CACHE_ROOT": "vllm", "TORCHINDUCTOR_CACHE_DIR": "inductor",
        "TORCH_EXTENSIONS_DIR": "torch_extensions", "CUDA_CACHE_PATH": "cuda",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": "fa4_cute", "FLASHINFER_WORKSPACE_BASE": "flashinfer",
    }.items():
        env[var] = str(local / path)

    settings = {name: env[name] for name in (
        "BATCH", "N", "FSDP", "SP", "TP", "STEPS", "SAVE_FREQ", "VERL_ENV", "MAX_PROMPT", "MAX_RESPONSE",
        "RAY_ADDRESS", "FORMAL16_HEAD_IP", "FORMAL16_WORKER_IP", "FORMAL16_CPUS_PER_NODE", "FORMAL16_SAM3_PORT",
        "RUA_HARNESS_SERVER_N", "SESSIONS_PER_REPLICA", "ROLLOUT_GPU_MEMORY_UTILIZATION", "INITIAL_STATE_SAMPLING",
        "ACTOR_DYNAMIC_BSZ", "LIBERO_MESA_DIR", "NCCL_SOCKET_IFNAME", "GLOO_SOCKET_IFNAME",
    )}
    settings.update(estimator=estimator, prism_profile=profile, gpu_count=16, nodes=2,
                    run_dir=str(run), hydra_overrides=args.override)
    compose_settings = run / "compose-settings_prism.json"
    if args.mode == "train":
        if not (run / "cluster-ok_prism.json").is_file() or not (run / "compose-check_prism.json").is_file():
            parser.error("Run cluster verification and compose before training")
        if not compose_settings.is_file() or json.loads(compose_settings.read_text()) != settings:
            parser.error("The train arguments differ from compose. Use the same environment and Hydra overrides.")

    env["EPISODES"], env["VAL_EPISODES"], env["TOOL_CONFIG"] = prepare_libero(root, run, estimator == "prism")
    entry = root / "rl/scripts/run_rl_libero_prism.sh"
    command = ["bash", str(entry), *hydra_flags(env, root, estimator, profile), *args.override]
    python = str(Path(env["VERL_ENV"]) / "bin/python")
    if args.mode == "compose":
        env.update(CUDA_VISIBLE_DEVICES="", VERL_ENGINE_DEVICE="cuda", VERL_ENGINE_VENDOR="nvidia")
        command_text = subprocess.check_output(command, env={**env, "DRY_RUN": "1"}, cwd=root, text=True).strip()
        argv = shlex.split(command_text)
        if argv[:3] != ["python", "-m", "fast_rua.trainer.main_prism"]:
            raise RuntimeError("The Fast-RUA dry-run did not resolve to the PRISM entrypoint")
        with tempfile.NamedTemporaryFile(dir=run, suffix=".yaml") as out:
            subprocess.run([python, *argv[1:], "--cfg", "job"], cwd=root, env=env, stdout=out, check=True)
            subprocess.run([python, str(here / "verify_9b_config_prism.py"), out.name, "train"],
                           cwd=root, env=env, check=True)
            write(run / "hydra-job_prism.yaml", Path(out.name).read_text())
        write(run / "upstream-command_prism.sh", command_text + "\n")
        write_json(compose_settings, settings)
        return

    with ExitStack() as stack:
        checkout = (root / "3rdparty/verl/src").resolve()
        if checkout.stat().st_uid != os.geteuid():
            git_dir = stack.enter_context(tempfile.TemporaryDirectory(prefix="rua16-prism-git-", dir="/tmp"))
            git_config = str(Path(git_dir) / "config")
            subprocess.run(["git", "config", "--file", git_config, "--add", "safe.directory", str(checkout)], check=True)
            env["GIT_CONFIG_GLOBAL"] = git_config
        write_json(run / "launch-settings_prism.json", settings)
        print(f"Training logs: {run}/train.log", flush=True)
        with (run / "driver.log").open("a") as log:
            subprocess.run(command, env={**env, "DRY_RUN": "0"}, cwd=root, stdout=log,
                           stderr=subprocess.STDOUT, check=True)


if __name__ == "__main__":
    main()
