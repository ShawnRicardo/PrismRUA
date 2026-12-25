"""Connect the PRISM estimator to Fast-RUA's transfer-queue training path."""

from collections import defaultdict

import torch
import transfer_queue as tq
from tensordict import TensorDict

from fast_rua.trainer.advantages_prism import PrismOptions, fill_token_advantages, group_advantages
from fast_rua.trainer.replay_buffer_prism import PearReplayBufferPrism, extra_dict
from fast_rua.trainer.trainer import PearSerialTrainer, PearTrainer
from verl.trainer.ppo.core_algos import get_adv_estimator_fn, register_adv_est


def center_positive(advantages, masks, indices, directions):
    # Weight by policy tokens, not by trajectory length averages.
    eligible = []
    for i, routing in zip(indices, directions, strict=True):
        valid = (masks[i] == 1)
        for route, spans, _ in routing:
            if route == "code_error":
                for lo, hi in spans:
                    valid[lo:hi] = False
        eligible.append((advantages[i], valid))
    count = sum(valid.sum() for _, valid in eligible)
    total = sum((adv * valid).sum(dtype=torch.float64) for adv, valid in eligible)
    shift = (total / count.clamp_min(1)).clamp_min(0)
    for adv, valid in eligible:
        adv.sub_(valid * shift.to(adv.dtype))


@register_adv_est("prism")
def compute_prism_advantage(masks, groups, options):
    advantages = [torch.zeros_like(mask, dtype=torch.float32) for mask in masks]
    routing_counts = defaultdict(int)
    for indexed_rollouts in groups.values():
        indices, group = zip(*indexed_rollouts, strict=True)
        directions, _, _ = group_advantages(group, options)
        for i, row, routing in zip(indices, group, directions, strict=True):
            fill_token_advantages(advantages[i], masks[i], row["turns"], routing)
            for route, _, _ in routing:
                routing_counts[route] += 1
        center_positive(advantages, masks, indices, directions)
    return torch.nested.as_nested_tensor(advantages, layout=torch.jagged), routing_counts


class PrismTrainerMixin:
    def _replay_buffer_class(self, sampler_cls):
        super()._replay_buffer_class(sampler_cls)
        return PearReplayBufferPrism

    def _replay_buffer_kwargs(self, replay_buffer_kwargs):
        return {**super()._replay_buffer_kwargs(replay_buffer_kwargs),
                "prism_options": PrismOptions.from_config(self.config.prism)}

    def _compute_advantage(self, batch, metrics):
        fields = ["response_mask", "extra_fields"]
        data = tq.kv_batch_get(keys=batch.keys, partition_id=batch.partition_id, select_fields=fields)
        masks = list(data["response_mask"].unbind())
        groups = defaultdict(list)
        anchors = []
        truncated_indices = []
        unlocalized_errors = 0
        for i, (key, tag, value) in enumerate(zip(batch.keys, batch.tags, data["extra_fields"], strict=True)):
            if tag.get("is_padding"):
                continue
            extra = extra_dict(value)
            trajectory = extra["prism"]
            groups[key.split("_", 1)[0]].append((i, trajectory))
            if extra.get("prism_fifo_anchor"):
                anchors.append(key)
            unlocalized_errors += sum(turn.get("unlocalized_code_errors", 0) for turn in trajectory["turns"])
            if trajectory["truncated"]:
                truncated_indices.append(i)

        options = PrismOptions.from_config(self.config.prism)
        estimate = get_adv_estimator_fn("prism")
        advantages, routes = estimate(masks, groups, options)
        tensors = {"advantages": advantages, "returns": advantages.clone()}
        output = TensorDict(tensors, batch_size=len(batch))
        batch = tq.kv_batch_put(keys=batch.keys, partition_id=batch.partition_id, fields=output)
        if anchors and self.config.actor_rollout_ref.actor.policy_loss.loss_mode == "vanilla":
            # A historical anchor's denominator is the policy that generated it.
            old = tq.kv_batch_get(keys=anchors, partition_id=batch.partition_id, select_fields=["rollout_log_probs"])
            old["old_log_probs"] = old.pop("rollout_log_probs")
            tq.kv_batch_put(keys=anchors, partition_id=batch.partition_id, fields=old)
        metrics.update({f"training/prism/request_routes/{route}": count for route, count in routes.items()})
        metrics["training/prism/response_budget_truncations"] = len(truncated_indices)
        metrics["training/prism/unlocalized_code_errors"] = unlocalized_errors
        return batch


class PearSerialTrainerPrism(PrismTrainerMixin, PearSerialTrainer):
    pass


class PearTrainerPrism(PrismTrainerMixin, PearTrainer):
    pass
