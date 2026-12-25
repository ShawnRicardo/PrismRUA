# Sourced by Fast-RUA's official evaluation and GRPO entrypoints.
case "$GPU" in
  l20) GPUS_PER_NODE=${RUA9B_GPU_COUNT:?set GPUs per L20 node}; TP=${TP:-1} ;;
  a800) GPUS_PER_NODE=${RUA9B_GPU_COUNT:-4}; TP=${TP:-2} ;;
  *) echo "Expected GPU=l20 or GPU=a800" >&2; exit 2 ;;
esac
SESSIONS_PER_REPLICA=${SESSIONS_PER_REPLICA:-2}
MODEL_MODULES=fast_rua.models.qwen3_5.tool_parser
model_image_tokens() {
  echo $(( (($1 + 16) / 32) * (($2 + 16) / 32) ))
}
MODEL_ARGS=(
  +qwen3_5=config
  actor_rollout_ref.model.path="$MODEL"
  '+actor_rollout_ref.model.override_config.attn_implementation={text_config:flash_attention_2,vision_config:sdpa}'
  +data.apply_chat_template_kwargs.enable_thinking=true
  +data.apply_chat_template_kwargs.reasoning_effort=low
  actor_rollout_ref.actor.fsdp_config.use_gpu_backend=false
)
MODEL_ROLLOUT_ARGS=(
  actor_rollout_ref.rollout.tensor_model_parallel_size="$TP"
  actor_rollout_ref.rollout.kernels=null
  '+actor_rollout_ref.rollout.custom.lmcache={enable:false}'
  '+actor_rollout_ref.rollout.engine_kwargs.vllm.attention_config={backend:FLASH_ATTN,flash_attn_version:2}'
  actor_rollout_ref.rollout.engine_kwargs.vllm.mm_encoder_attn_backend=TORCH_SDPA
  actor_rollout_ref.rollout.enforce_eager=true
  actor_rollout_ref.rollout.max_num_batched_tokens=4096
)
MODEL_TRAINING_ARGS=(
  trainer.save_freq="${SAVE_FREQ:-1}"
  actor_rollout_ref.actor.fsdp_config.fsdp_size="${FSDP:-$GPUS_PER_NODE}"
  actor_rollout_ref.actor.fsdp_config.ulysses_sequence_parallel_size="${SP:-1}"
  actor_rollout_ref.actor.fsdp_config.param_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload=true
  actor_rollout_ref.actor.fsdp_config.optimizer_offload_step=false
  actor_rollout_ref.model.enable_activation_offload=true
  actor_rollout_ref.model.gradient_checkpointing_retain_attention=false
  actor_rollout_ref.actor.ppo_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="$MAX_MODEL_LEN"
  actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=1
  actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=1
  '+transfer_queue.backend.SimpleStorage.required_node_resource=trainer'
)
