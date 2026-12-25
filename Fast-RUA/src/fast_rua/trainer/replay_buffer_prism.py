"""PRISM group filtering and bounded same-initial-state success replay."""

from collections import Counter, defaultdict, deque
from dataclasses import replace
import random

import transfer_queue as tq

from fast_rua.trainer.advantages_prism import group_advantages, has_training_signal
from fast_rua.trainer.replay_buffer import PearReplayBuffer
from verl.utils import tensordict_utils as tu


def single_anchor():
    return deque(maxlen=1)


def extra_dict(value):
    return getattr(value, "data", value)


class PearReplayBufferPrism(PearReplayBuffer):
    def __init__(self, *, prism_options, **kwargs):
        super().__init__(**kwargs)
        self.prism_options = prism_options
        self.anchor_keys = defaultdict(single_anchor)
        self.prism_decisions = {}
        self.prism_replacements = {}
        self.prism_metrics = Counter()
        self.prism_suites = defaultdict(Counter)
        self.prism_rng = random.Random(kwargs.get("seed", 0))

    def _dapo_filtered_keys(self, partition_id):
        if partition_id == "val" or self.filter_groups_metric is None:
            return super()._dapo_filtered_keys(partition_id)
        finished = self.finished_keys[partition_id]
        for uid in self.prism_decisions.keys() - finished:
            del self.prism_decisions[uid]
            self.prism_replacements.pop(uid, None)
        pending = finished - self.prism_decisions.keys()
        # Native statistics and the adaptive initial-state sampler see the original terminal outcomes.
        super()._dapo_filtered_keys(partition_id)
        groups = defaultdict(list)
        for key, tag in self.partitions[partition_id].items():
            uid = key.split("_", 1)[0]
            if uid in pending:
                groups[uid].append((key, tag))
        for uid in sorted(pending):
            self._judge_prism_group(uid, sorted(groups[uid]), partition_id)
        discarded = {uid: result for uid, result in self.prism_decisions.items() if result is not None}
        return set(discarded), Counter(discarded.values())

    def _judge_prism_group(self, uid, samples, partition_id):
        keys, tags = zip(*samples, strict=True)
        fields = tq.kv_batch_get(keys=list(keys), partition_id=partition_id, select_fields=["extra_fields"])
        extras = [extra_dict(value) for value in fields["extra_fields"]]
        group = [value["prism"] for value in extras]
        env = extras[0]["episode"]["env"]
        identity = tuple(env[field] for field in ("suite", "task_id", "trial_id"))
        if len(group) != self.rollout_n or any(extra["episode"]["env"] != env for extra in extras):
            raise ValueError(f"PRISM expected {self.rollout_n} siblings from one initial state: {uid}")
        directions, stage_signal, quality_signal = group_advantages(group, self.prism_options)
        error_signatures = {
            tuple((i, row.get("err_line")) for i, row in enumerate(episode["turns"]) if row["code_error"])
            for episode in group
        }
        error_signal = self.prism_options.enable_request_routing and len(error_signatures) > 1
        successes = [i for i, row in enumerate(group) if row["success"] and not row.get("truncated")]
        self.prism_metrics["groups"] += 1
        if not successes:
            self.prism_metrics["all_zero_groups"] += 1
            if stage_signal:
                stage_options = replace(self.prism_options, enable_quality_margin=False, enable_request_routing=False)
                stage_only, _, _ = group_advantages(group, stage_options)
                self.prism_metrics["all_zero_stage_activated"] += has_training_signal(stage_only)
        if (stage_signal or quality_signal or error_signal) and has_training_signal(directions):
            self.prism_decisions[uid] = None
        elif not successes and self.prism_options.enable_fifo_replay and identity in self.anchor_keys:
            # Reserve a row now, before subsequent groups can overwrite a FIFO slot.
            anchor_key, anchor_tag = self.anchor_keys[identity][-1]
            anchor = tq.kv_batch_get(keys=[anchor_key], partition_id="prism_anchors")
            position = self.prism_rng.randrange(len(keys))
            self.prism_replacements[uid] = (keys[position], dict(anchor_tag), anchor)
            self.prism_decisions[uid] = None
        else:
            self.prism_decisions[uid] = float(bool(successes))

        suite = self.prism_suites[identity[0]]
        suite["judged"] += 1
        suite["discarded"] += self.prism_decisions[uid] is not None
        if self.prism_options.enable_fifo_replay:
            for i in successes:
                key = keys[i]
                anchor = tq.kv_batch_get(keys=[key], partition_id=partition_id)
                tq.kv_batch_put(keys=[key], fields=anchor, partition_id="prism_anchors")
                fifo = self.anchor_keys[identity]
                if fifo:
                    oldest, _ = fifo.popleft()
                    if oldest != key:
                        tq.kv_clear(keys=[oldest], partition_id="prism_anchors")
                fifo.append((key, tags[i]))

    def sample(self, global_steps, partition_id, batch_size):
        batch, metrics = super().sample(global_steps, partition_id, batch_size)
        if partition_id != "train":
            return batch, metrics
        replacements = 0
        for index, key in enumerate(batch.keys):
            uid = key.split("_", 1)[0]
            pending = self.prism_replacements.get(uid)
            if pending is None or key != pending[0]:
                continue
            _, tag, anchor = pending
            # The trajectory's tensors and its generating policy logprobs travel together.
            # Use the current sibling UID but retain the original policy-version tags.
            extra = extra_dict(anchor["extra_fields"][0])
            extra = {**extra, "prism_fifo_anchor": True}
            tu.assign_non_tensor_stack(anchor, "extra_fields", [extra])
            tu.assign_non_tensor_stack(anchor, "uid", [uid])
            tag["global_steps"] = batch.tags[index]["global_steps"]
            tq.kv_batch_put(keys=[key], fields=anchor, tags=[tag], partition_id=partition_id)
            batch.tags[index] = tag
            del self.prism_replacements[uid]
            replacements += 1
        prefix = "training/prism"
        counts = self.prism_metrics
        metrics.update({f"{prefix}/{key}": counts[key] for key in (
            "groups", "all_zero_groups", "all_zero_stage_activated",
        )})
        if counts["all_zero_groups"]:
            metrics[f"{prefix}/all_zero_stage_activation_rate"] = (
                counts["all_zero_stage_activated"] / counts["all_zero_groups"]
            )
        metrics[f"{prefix}/fifo_replacements"] = replacements
        # Keep the inherited raw uniform-reward statistic under an unambiguous label.
        for name in tuple(metrics):
            if name.endswith("/zero_variance_drop_rate"):
                metrics[name.replace("/zero_variance_drop_rate", "/raw_outcome_uniform_rate")] = metrics.pop(name)
        for suite, amounts in self.prism_suites.items():
            suite_prefix = f"training/libero_suite/{suite}"
            metrics[f"{suite_prefix}/zero_variance_drop_rate"] = amounts["discarded"] / amounts["judged"]
        self.prism_suites.clear()
        counts.clear()
        return batch, metrics
