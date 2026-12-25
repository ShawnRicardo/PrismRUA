"""Validate the composed job and constraints without creating Ray actors or a CUDA context."""
import json
import itertools
import os
import sys
from pathlib import Path
from omegaconf import OmegaConf
from fast_rua.trainer.config import RunConfig
from verl.utils.config import omega_conf_to_dataclass, validate_config
from verl.trainer.ppo.utils import need_critic, need_reference_policy
from fast_rua.agent_loop.dataset import EpisodeDataset
from vllm.config.attention import AttentionConfig

path, phase = Path(sys.argv[1]), sys.argv[2]
cfg = OmegaConf.load(path)
work = Path(os.environ["WORK_DIR"]).resolve()
run = path.parent
root = Path(os.environ["FAST_RUA_ROOT"])
def require(condition, msg):
    if not condition: raise ValueError(msg)

RunConfig(cfg).prepare()
ar = cfg.actor_rollout_ref
r = ar.rollout
actor = ar.actor
mode = cfg.trainer.v1.trainer_mode
omega_conf_to_dataclass(r)
omega_conf_to_dataclass(actor.fsdp_config)
require(Path(ar.model.path).resolve() == (work/"models/Fast-RUA-9B-SFT").resolve(), "model root")
require((Path(ar.model.path)/"model.safetensors").is_file(), "missing weights")
require(r.agent.default_agent_loop == r.multi_turn.format == "rua_harness_native", "native loop")
require(not actor.fsdp_config.use_gpu_backend and r.kernels is None and not r.custom.lmcache.enable, "hardware override")
attn = ar.model.override_config.attn_implementation
require(attn.text_config == "flash_attention_2" and attn.vision_config == "sdpa", "text/vision dispatch")
require(r.engine_kwargs.vllm.attention_config.flash_attn_version == 2 and r.agent.num_workers > 0, "vLLM/worker sizing")
AttentionConfig(**dict(r.engine_kwargs.vllm.attention_config))
def split_keys(file):
    data = json.loads(Path(file).read_text())["env"]
    keys = []
    for spec in data if isinstance(data,list) else [data]:
        def values(key):
            value = spec[key]
            return EpisodeDataset._parse_range(value) if isinstance(value,str) else value
        keys.extend(itertools.product(values("suite"),values("task_id"),values("trial_id")))
    require(len(keys)==len(set(keys)),"duplicate task/seed")
    return set(keys)
train_keys = split_keys(cfg.data.train_files[0])
val_keys = split_keys(cfg.data.val_files[0])
pilot_key = {("libero_10",0,40)}
evaluation_keys = set(itertools.product(["libero_10"], range(10), (40,41,42)))
if phase=="train":
    suites = ("libero_spatial", "libero_object", "libero_goal", "libero_10") if os.environ.get(
        "RUA9B_SPLIT", "libero_all"
    ) == "libero_all" else ("libero_10",)
    require(train_keys==set(itertools.product(suites,range(10),range(50))) and
            val_keys==set(itertools.product(suites,range(10),range(40,50))), "official Fast-RUA training split (0-49 train, 40-49 val)")
else:
    require(train_keys==val_keys==(pilot_key if phase=="pilot" else evaluation_keys-pilot_key),"evaluation split")
# Shared storage keeps each project category under its own numbered directory.
roots = [work, *((work / name).resolve() for name in ("models", "datasets", "envs", "runs"))]
def in_project(path):
    resolved = path.resolve()
    return any(resolved.is_relative_to(base) for base in roots)

paths = [*cfg.data.train_files, *cfg.data.val_files, r.multi_turn.tool_config_path, ar.model.path]
for f in paths:
    require(in_project(Path(f)) and Path(f).exists(), "shared data path: " + str(f))
resolved_runtime = {}
for key in ["LIBERO_PYTHON","LIBERO_MESA_DIR","LIBERO_CONFIG_PATH","RUA_HARNESS_LIBERO_ENV","RUA_HARNESS_LIBERO_PYTHON","RUA_HARNESS_PYTHON","RUA_HARNESS_HOST_LIB"]:
    f = Path(cfg.ray_kwargs.ray_init.runtime_env.env_vars[key])
    require(f.exists() and in_project(f), key+"="+str(f))
    resolved_runtime[key] = str(f.resolve())
for key in ("SAM3_PYTHON","SAM3_CHECKPOINT_PATH","VERL_ENV"):
    ref = Path(os.environ[key])
    f = ref/"bin/python" if key=="VERL_ENV" else ref
    require(f.exists() and in_project(f), key+"="+str(f))
    resolved_runtime[key] = str(f.resolve())
require((root/cfg.data.custom_cls.path).is_file() and (root/r.agent.agent_loop_config_path).is_file(),"source configs")
gpu_count = 16 if phase == "train" else 1
require(cfg.ray_kwargs.ray_init.address == os.environ["RAY_ADDRESS"], "Ray allocation")
if phase == "train":
    require(mode == "colocate_async" and cfg.trainer.nnodes == 2 and cfg.trainer.n_gpus_per_node == 8
            and r.nnodes == 0 and ar.hybrid_engine and r.free_cache_engine and r.enable_sleep_mode, "serial pool")
    require(r.tensor_model_parallel_size == int(os.environ["TP"]) and
            gpu_count % r.tensor_model_parallel_size == 0 and
            actor.fsdp_config.fsdp_size == int(os.environ.get("FSDP", str(gpu_count))), "parallel sizes")
    sp=actor.fsdp_config.ulysses_sequence_parallel_size
    require(gpu_count % sp == 0 and actor.ppo_mini_batch_size*r.n % (gpu_count//sp) == 0, "DP divisibility")
    require(cfg.trainer.nnodes * cfg.trainer.n_gpus_per_node == gpu_count, "Ray trainer resources")
    require(ar.model.enable_activation_offload and actor.fsdp_config.optimizer_offload and actor.fsdp_config.param_offload, "offload")
    estimator, profile = os.environ["PRISM_ESTIMATOR"], os.environ["PRISM_PROFILE"]
    require(cfg.algorithm.adv_estimator == estimator and r.n == int(os.environ["N"]), "advantage estimator / group size")
    loop = "config_prism.yaml" if estimator == "prism" else "config.yaml"
    require(Path(r.agent.agent_loop_config_path).name == loop, "agent loop configuration")
    require(cfg.trainer.total_training_steps == int(os.environ["STEPS"]) and
            cfg.trainer.save_freq == int(os.environ["SAVE_FREQ"]), "training and checkpoint cadence")
    require(actor.fsdp_config.ulysses_sequence_parallel_size == int(os.environ["SP"]) and
            8 % r.tensor_model_parallel_size == 0 and 16 % actor.fsdp_config.fsdp_size == 0, "node mesh")
    require(cfg.transfer_queue.backend.SimpleStorage.num_data_storage_units == 16, "transfer queue sharding")
    for split, dataset in (("train", cfg.data.train_files[0]), ("val", cfg.data.val_files[0])):
        definition = json.loads(Path(dataset).read_text())
        env_type = "libero_gso_prism.LiberoGsoEnvPrism" if estimator == "prism" else "libero_gso.LiberoGsoEnv"
        require(definition["env_class"] == "fast_rua.envs.rua_harness." + env_type, "dataset environment")
        specs = definition["env"] if isinstance(definition["env"], list) else [definition["env"]]
        collect = [False] if estimator == "prism" and split == "val" else None
        require(all(spec.get("prism_collect") == collect for spec in specs), "training-only telemetry")
    require(profile == "core" and cfg.prism.const_length_norm is None and
            cfg.prism.overlong_filtering is False, "pure PRISM")
    require(actor.loss_agg_mode == "token-mean" and actor.policy_loss.loss_mode == "bypass_mode"
            and actor.clip_ratio_low == actor.clip_ratio_high == 0.2, "baseline actor")
    for corr in (cfg.algorithm.rollout_correction, actor.policy_loss.rollout_correction):
        require(corr.bypass_mode and corr.score_centering and corr.loss_type == "reinforce", "REINFORCE")
    require(r.topk_log_probs == 32 and r.top_k == -1 and r.temperature == r.top_p == 1.0, "sampler")
    require(cfg.trainer.max_actor_ckpt_to_keep == 2 and cfg.trainer.resume_mode == "disable", "checkpoint")
    require(cfg.data.train_batch_size == actor.ppo_mini_batch_size == int(os.environ["BATCH"]), "group batch")
    require(r.max_model_len == int(os.environ["MAX_PROMPT"]) + int(os.environ["MAX_RESPONSE"]), "context")
    require(cfg.run_sizes.sessions_per_replica == int(os.environ["SESSIONS_PER_REPLICA"]), "replica sessions")
    require(int(os.environ["RUA_HARNESS_SERVER_N"]) == 64, "sim slots")
    require(cfg.algorithm.filter_groups.enable and not cfg.trainer.val_before_train and cfg.trainer.test_freq < 0,
            "group filtering and held-out validation")
    if len(suites) == 4:
        worker_env = cfg.ray_kwargs.ray_init.runtime_env.env_vars
        require(worker_env.get("RUA9B_TRAIN_TELEMETRY") == "1", "per-suite telemetry")
        cache_root = Path(worker_env["LOCAL_DIR"])
        require(cache_root.is_relative_to("/tmp") and cache_root != Path("/tmp"), "node-local JIT root")
        require(worker_env["TRITON_CACHE_DIR"] == os.environ["TRITON_CACHE_DIR"] == str(cache_root / "triton"),
                "driver and Ray Triton cache paths")
        require(all(isinstance(v, str) for v in worker_env.values()), "Ray env vars must be strings")
    require(cfg.trainer.v1.sampler.max_inflight_sessions >= r.n, "replica capacity must fit one group")
    validate_config(config=cfg, use_reference_policy=need_reference_policy(cfg), use_critic=need_critic(cfg))
info = {"mode": phase, "estimator": cfg.algorithm.adv_estimator, "profile": os.environ["PRISM_PROFILE"], "trainer_mode": mode, "rollout_tp": r.tensor_model_parallel_size,
        "gpu_count": gpu_count, "fsdp": actor.fsdp_config.fsdp_size, "sp": actor.fsdp_config.ulysses_sequence_parallel_size,
        "model": str(ar.model.path), "rollout_n": r.n, "agent_workers": r.agent.num_workers,
        "sessions": cfg.trainer.v1.sampler.max_inflight_sessions, "max_model_len":r.max_model_len,
        "train_batch_size":cfg.data.train_batch_size,"text_attention":attn.text_config,
        "vision_attention":attn.vision_config,"vllm_fa_version":2,"hardware_kernels":False,
        "train_file_rows":len(train_keys),"val_file_rows":len(val_keys),"checked_paths":list(map(str,paths)),
        "runtime_realpaths":resolved_runtime,"hydra_and_static_checks":"passed"}
(run/"compose-check_prism.json").write_text(json.dumps(info,indent=2)+"\n")
print(json.dumps(info))
