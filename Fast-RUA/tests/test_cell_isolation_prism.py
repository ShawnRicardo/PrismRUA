import asyncio
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import torch

from fast_rua.envs.rua_harness.env_prism import RuaHarnessLiberoEnvPrism
from fast_rua.envs.rua_harness.native_loop_prism import NativeRuaHarnessAgentLoopPrism
from fast_rua.envs.rua_harness.tool_parser import NativeRuaHarnessParser
from fast_rua.envs.rua_harness.tool_spans_prism import decode_reply, failed_tool_spans
from fast_rua.trainer.advantages_prism import PrismOptions, fill_token_advantages, group_advantages, has_training_signal
from rua_harness.kernel.host import Stop
from rua_harness.kernel.host_prism import KernelPrism
from test_golden_prism import trajectory


SCENE = {"goal_truth": [False, False], "acquired": [False, False], "moved": [False, False],
         "targets": [], "official_goal": False}


def xml(code):
    return f"<tool_call>\n<function=python>\n<parameter=code>\n{code}\n</parameter>\n</function>\n</tool_call>"


def call(code):
    return SimpleNamespace(name="python", arguments=json.dumps({"code": code}))


def fake_parser(block):
    code = block.split("<parameter=code>\n", 1)[1].split("\n</parameter>", 1)[0]
    return "", [call(code)]


class TextTokens:
    def decode(self, ids, **kwargs):
        return "".join(ids)


def final_advantages(turn, count, *, truncated=False):
    row = trajectory([turn], truncated=truncated)
    options = PrismOptions()
    directions, _, _ = group_advantages([row], options)
    output = torch.zeros(count)
    mask = torch.zeros(count, dtype=torch.int64)
    mask[turn["start"]:turn["end"]] = 1
    fill_token_advantages(output, mask, row["turns"], directions[0])
    return output, directions


class SpanTests(unittest.TestCase):
    def test_equal_blocks_and_following_success(self):
        text = "reason\n" + xml("items.pop()") + "\n" + xml("items.pop()") + "\n" + xml("robot.state()")
        calls = [call("items.pop()"), call("items.pop()"), call("robot.state()")]
        spans, missed = failed_tool_spans(TextTokens(), list(text), calls, [(1, None)], fake_parser)
        start = text.rfind(xml("items.pop()"))
        self.assertEqual(spans, [(start, start + len(xml("items.pop()")))])
        self.assertEqual(missed, 0)

    def test_ambiguous_markup_does_not_shift_blame(self):
        tool = xml("x = 1")
        for text, calls in (
            ("<tool_call>" + tool, [call("x = 1")]),
            (tool + xml("missing"), [call("missing")]),
            (tool + xml("missing"), [call("missing"), call("x = 1")]),
        ):
            self.assertEqual(failed_tool_spans(TextTokens(), list(text), calls, [(0, None)], fake_parser), ([], 1))

    def test_exclude_token_shared_with_next_good_block(self):
        failed, good = xml("missing"), xml("robot.state()")
        ids = [*failed.removesuffix("</tool_call>"), "</tool_call><tool_call>", *good.removeprefix("<tool_call>")]
        spans, missed = failed_tool_spans(TextTokens(), ids, [call("missing"), call("robot.state()")],
                                          [(0, None)], fake_parser)
        self.assertEqual((spans, missed), ([(0, len(failed.removesuffix("</tool_call>")))], 0))

    def test_escaped_json_line_keeps_valid_prefix(self):
        code = 'x = "一"\nmissing()'
        text = "<tool_call>" + json.dumps({"name": "python", "arguments": {"code": code}}) + "</tool_call>"
        spans, missed = failed_tool_spans(TextTokens(), list(text), [call(code)], [(0, 2)],
                                          lambda _: ("", [call(code)]))
        self.assertEqual((spans, missed), ([(text.index("missing"), len(text))], 0))

    def test_unlocalized_errors_have_no_token_signal_and_bad_offsets_fail(self):
        turn = {**SCENE, "start": 2, "end": 8, "code_error": True, "error_spans": [], "steps": 0,
                "physical_anomaly": False}
        output, directions = final_advantages(turn, 11)
        self.assertFalse(has_training_signal(directions))
        self.assertEqual(output.count_nonzero().item(), 0)
        for spans in [[(1, 4)], [(3, 9)], [(3, 5), (4, 6)]]:
            with self.assertRaises(ValueError):
                final_advantages({**turn, "error_spans": spans}, 11)


class NativeCellTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        work = Path(os.environ["WORK_DIR"])
        from transformers import AutoTokenizer

        cls.python = str(work / "envs/9b-runtime/harness/bin/python")
        cls.tokenizer = AutoTokenizer.from_pretrained(work / "models/Fast-RUA-9B-SFT", local_files_only=True)
        cls.parser = NativeRuaHarnessParser(cls.tokenizer)
        cls.parser.set_tools([{"type": "function", "function": {"name": "python", "parameters": {
            "type": "object", "properties": {"code": {"type": "string"}}, "required": ["code"],
        }}}])

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix="prism-test-", dir="/tmp")
        self.addCleanup(directory.cleanup)
        self.kernel = KernelPrism(Path(directory.name) / "workspace", self.dispatch, python=self.python,
                                  proxy="rua_harness.benches.libero.proxy", total_s=20)
        self.addCleanup(self.kernel.close)

    @staticmethod
    def dispatch(name, args, kwargs):
        if name == "wait":
            raise Stop("Test episode ends")
        return {"position": [0, 0, 0]}

    def run_reply(self, codes, *, terminal=False):
        start = 3
        text = "先检查，🧪\n" + "\n".join(xml(code) for code in codes) + self.tokenizer.eos_token
        ids = self.tokenizer.encode(text, add_special_tokens=False)
        self.reply_ids = ids
        decoded = decode_reply(self.tokenizer, ids)
        _, calls = self.parser.extract_text(decoded)
        self.assertEqual(len(calls), len(codes))
        data = SimpleNamespace(tool_calls=calls, response_ids=ids, assistant_turns=1, metrics={})
        loop = NativeRuaHarnessAgentLoopPrism.__new__(NativeRuaHarnessAgentLoopPrism)
        loop.tokenizer = self.tokenizer
        loop.tool_parser = self.parser
        loop.prism_scene = dict(SCENE)
        turn = {**SCENE, "start": start, "end": start + len(ids), "steps": 0, "code_error": False,
                "physical_anomaly": False, "query_sig": []}
        loop.prism_turns = [turn]
        loop.action_errors = []
        loop.reply_limit = None
        loop.episode = SimpleNamespace(done=False)
        loop.episode.update = lambda result: setattr(loop.episode, "done", result["done"])
        env = RuaHarnessLiberoEnvPrism("libero_10", 0, 0)
        env.session = SimpleNamespace(
            prism_telemetry=lambda: {"goals": [], **SCENE},
            prism_blocked=False, prism_dropped=False, prism_empty_grasp=False,
        )
        outcomes = []

        async def step(episode, action):
            env.prism_cell = self.kernel.run(action["arguments"]["code"])
            outcomes.append(env.prism_cell)
            return [{"text": "feedback"}], {"done": env.prism_cell.stopped and terminal,
                                             "prism_turn": env._prism_turn("cell", 0)}

        async def resume(agent_data, *feedback):
            return feedback

        loop.tool = SimpleNamespace(step=step)
        loop._resume_generating = resume
        asyncio.run(loop._handle_processing_tools_state(data))
        output, _ = final_advantages(turn, len(ids) + 5)
        # Inspect the actual original token IDs receiving the penalty.
        scored = [decode_reply(self.tokenizer, ids[lo - start:hi - start]) for lo, hi in turn.get("error_spans", [])]
        return turn, output, scored, outcomes

    def test_repeated_cell_first_ok_second_fails_then_third_ok(self):
        self.assertIsNone(self.kernel.run("items = [1]").error)
        turn, output, scored, outcomes = self.run_reply(["items.pop()", "items.pop()", "robot.state()"])
        self.assertEqual([bool(row.error) for row in outcomes], [False, True, False])
        self.assertEqual(turn["unlocalized_code_errors"], 0)
        lo, hi = turn["error_spans"][0]
        self.assertEqual(len(scored), 1)
        self.assertEqual(scored[0].count("items.pop()"), 1)
        self.assertNotIn("robot.state", scored[0])
        prefix = decode_reply(self.tokenizer, self.reply_ids[:lo - turn["start"]])
        self.assertIn("items.pop()", prefix)
        expected = torch.zeros_like(output)
        expected[lo:hi] = -0.15
        torch.testing.assert_close(output, expected)
        torch.testing.assert_close(final_advantages(turn, len(output), truncated=True)[0], expected)

    def test_prior_traceback_uses_current_call_line(self):
        self.assertIsNone(self.kernel.run("def previous():\n    x = []\n    x.append(0)\n    return x[9]").error)
        turn, _, scored, outcomes = self.run_reply([
            "robot.state()\nprevious()\nprint(1)\nprint(2)", "robot.state()",
        ])
        self.assertEqual(outcomes[0].error_line, 2)
        self.assertIn("line 4:", outcomes[0].error)
        self.assertEqual(turn["err_line"], 2)
        self.assertEqual(len(scored), 1)
        self.assertIn("previous()", scored[0])
        self.assertNotIn("robot.state", scored[0])

    def test_multiple_errors_are_disjoint_and_stopped_cell_is_not_an_error(self):
        turn, _, scored, outcomes = self.run_reply(
            ["missing", "robot.state()", "another_missing", "robot.wait(1)", "never_executed"], terminal=True,
        )
        self.assertEqual(len(outcomes), 4)
        self.assertTrue(outcomes[-1].stopped)
        self.assertEqual(len(turn["error_spans"]), 2)
        self.assertIn("missing", scored[0])
        self.assertIn("another_missing", scored[1])
        self.assertTrue(all("robot." not in text and "never_executed" not in text for text in scored))


if __name__ == "__main__":
    unittest.main()
