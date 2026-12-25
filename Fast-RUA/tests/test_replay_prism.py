"""CPU integration check using a private Ray and TransferQueue instance."""

import tempfile
from types import SimpleNamespace
import unittest

import ray
import torch
import transfer_queue as tq

from fast_rua.trainer.advantages_prism import PrismOptions
from fast_rua.trainer.replay_buffer_prism import PearReplayBufferPrism, extra_dict
from fast_rua.trainer.trainer_prism import PrismTrainerMixin, compute_prism_advantage
from test_golden_prism import trajectory, turn
from verl.utils.tensordict_utils import assign_non_tensor_stack, list_of_dict_to_tensordict


def seed_group(uid, step, has_success, *, all_success=False, first_code_error=False):
    keys = [f"{uid}_{i}_0" for i in range(2)]
    fields, tags = [], []
    for i in range(2):
        success = all_success or (has_success and i == 0)
        mask = torch.tensor([1, 0, 1] if (success and i == 0) else [1])
        first_turn = turn(0, truth=(True, True)) if (all_success and i == 1) else turn(0)
        if first_code_error and i == 0 and not success:
            first_turn |= {"steps": 0, "code_error": True}
        turns = [first_turn]
        if success and i == 0:
            turns.append(turn(1, truth=(True, True)))
        fields.append({
            "uid": uid, "response_mask": mask, "loss_mask": mask.clone(),
            "rm_scores": mask.float() * float(success) / len(turns),
            "rollout_log_probs": torch.zeros_like(mask, dtype=torch.float32),
            "extra_fields": {
                "episode": {"env": {"suite": "libero_10", "task_id": 0, "trial_id": 0}, "executed_steps": 1},
                "rua_diagnostics": {"assistant_turns": len(turns)},
                "prism": trajectory(turns, success=success),
            },
        })
        tags.append({
            "status": "success", "global_steps": step, "min_global_steps": step, "max_global_steps": step,
            "response_len": len(mask), "seq_len": len(mask) + 2, "prompt_len": 2,
        })
    tq.kv_batch_put(keys=keys, fields=list_of_dict_to_tensordict(fields), partition_id="train", tags=tags)
    tq.kv_batch_put(
        keys=[uid], fields=list_of_dict_to_tensordict([{"uid": uid}]), partition_id="train",
        tags=[{"is_prompt": True, "status": "finished", "global_steps": step}],
    )


class PrismReplayTest(unittest.TestCase):
    def test_fifo_replaces_full_trajectory(self):
        with tempfile.TemporaryDirectory(prefix="prism-ray-", dir="/tmp") as directory:
            ray.init(address="local", num_cpus=4, num_gpus=0, include_dashboard=False, _temp_dir=directory)
            try:
                tq.init()
                self.check_fifo()
            finally:
                try:
                    tq.close()
                finally:
                    ray.shutdown()

    def check_fifo(self):
        options = PrismOptions()
        buffer = PearReplayBufferPrism(
            trainer_mode="colocate_async", trainer_config={}, max_off_policy_threshold=5, max_off_policy_strategy="drop",
            sampler_kwargs={}, rollout_n=2, max_inflight_sessions=None, max_inflight_sessions_by_tool={},
            filter_groups_metric="reward", refill_fn=lambda *_: 0, train_batch_size=1, gen_batch_size=1,
            prism_options=options,
        )
        seed_group("prior", 0, True)
        prior, _ = buffer.sample(global_steps=0, partition_id="train", batch_size=1)
        tq.kv_clear(keys=prior.keys, partition_id="train")
        seed_group("one", 1, True)
        first, _ = buffer.sample(global_steps=1, partition_id="train", batch_size=1)
        self.assertEqual(len(first), 2)
        fifo = next(iter(buffer.anchor_keys.values()))
        self.assertEqual((len(fifo),fifo.maxlen), (1,1))
        self.assertTrue(fifo[0][0].startswith("one_"))
        tq.kv_clear(keys=["one", *first.keys], partition_id="train")

        seed_group("two", 2, False)
        second, metrics = buffer.sample(global_steps=2, partition_id="train", batch_size=1)
        self.assertEqual(metrics["training/prism/fifo_replacements"], 1)
        rows = tq.kv_batch_get(keys=second.keys, partition_id="train", select_fields=[
            "uid", "extra_fields", "response_mask",
        ])
        self.assertEqual(list(rows["uid"]), ["two", "two"])
        extras = [extra_dict(value) for value in rows["extra_fields"]]
        self.assertEqual(sum(bool(extra.get("prism_fifo_anchor")) for extra in extras), 1)
        groups = {"two": [(i, extra["prism"]) for i, extra in enumerate(extras)]}
        masks = list(rows["response_mask"].unbind())
        advantages, _ = compute_prism_advantage(masks, groups, options)
        self.assertTrue(advantages.values().isfinite().all())
        self.assertTrue((advantages.values() != 0).any())
        for weights, mask in zip(advantages.unbind(), masks, strict=True):
            self.assertTrue((weights[mask == 0] == 0).all())

        truncated = next(i for i, extra in enumerate(extras) if not extra.get("prism_fifo_anchor"))
        flags = [
            {**extra, "prism": {**extra["prism"], "truncated": i == truncated}}
            for i, extra in enumerate(extras)
        ]
        assign_non_tensor_stack(rows, "extra_fields", flags)
        tq.kv_batch_put(keys=second.keys, partition_id="train", fields=rows.select("extra_fields"))
        stub = SimpleNamespace(config=SimpleNamespace(
            prism={"const_length_norm": None, "overlong_filtering": False},
            actor_rollout_ref=SimpleNamespace(actor=SimpleNamespace(policy_loss=SimpleNamespace(loss_mode="bypass_mode"))),
        ))
        updated = PrismTrainerMixin._compute_advantage(stub, second, {})
        post = tq.kv_batch_get(keys=updated.keys, partition_id="train", select_fields=[
            "advantages", "loss_mask", "response_mask",
        ])
        self.assertLess(post["advantages"].unbind()[truncated].item(),0)
        for field in ("loss_mask", "response_mask"):
            self.assertEqual(torch.count_nonzero(post[field].unbind()[truncated]).item(), 1)
        tq.kv_clear(keys=["two", *second.keys], partition_id="train")

        # All-success groups (2/2, differing turn lengths) are evicted while refreshing FIFO anchors,
        # and an all-zero Stage-0 failure group with a code_error still triggers FIFO anchor replay.
        seed_group("a_solved", 3, True, all_success=True)
        seed_group("b_errzero", 3, False, first_code_error=True)
        third, third_metrics = buffer.sample(global_steps=3, partition_id="train", batch_size=1)
        self.assertTrue(all(key.startswith("b_errzero_") for key in third.keys))
        self.assertTrue(fifo[-1][0].startswith("a_solved_"))
        self.assertEqual(third_metrics["training/prism/fifo_replacements"], 1)
        tq.kv_clear(keys=["b_errzero", *third.keys], partition_id="train")


if __name__ == "__main__":
    unittest.main()
