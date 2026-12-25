"""Native RuaHarness tool calls on Fast-RUA's stateful simulator and continuous token stream."""

import json
import time

from fast_rua.agent_loop.agent_loop import PearAgentLoop
from fast_rua.agent_loop.episode import EndReason
from fast_rua.agent_loop.protocol import InvalidAction
from fast_rua.envs.rua_harness.tool_spans_prism import decode_reply, failed_tool_spans, has_tool_markup
from verl.experimental.agent_loop.tool_agent_loop import AgentState
from verl.utils.profiler import simple_timer


class NativeRuaHarnessAgentLoopPrism(PearAgentLoop):
    reply_limit = None

    async def run(self, sampling_params, **kwargs):
        output = await super().run(sampling_params, **kwargs)
        output.extra_fields["rua_diagnostics"] = {
            "record_dir": self.record_dir,
            "wall_s": time.monotonic() - self.episode_started,
            "assistant_turns": self.model_turns,
            "action_errors": self.action_errors,
            "end_reason": self.budget_reason or self.end_reason.value,
        }
        if self.prism_scene is not None:
            spans = [[turn["start"], turn["end"]] for turn in self.prism_turns]
            output.extra_fields["turn_token_spans"] = spans
            output.extra_fields["prism"] = {
                "goals": self.prism_goals,
                "turns": self.prism_turns,
                "success": bool(self.episode.success and self.end_reason != EndReason.BUDGET),
                "called_finish": any(turn["called_finish"] for turn in self.prism_turns),
                "truncated": self.end_reason == EndReason.BUDGET and self.budget_reason is None,
            }
        return output

    async def _open_episode(self):
        self.episode_started = time.monotonic()
        self.model_turns = 0
        self.action_errors = []
        self.budget_reason = None
        content, result = await super()._open_episode()
        self.record_dir = result["record_dir"]
        self.prism_scene = result.get("prism_initial")
        self.prism_goals = self.prism_scene.pop("goals") if self.prism_scene is not None else None
        self.prism_turns = []
        self.tool_parser.set_tools(result["native_tools"])
        self.nudges_left = result["nudges"]
        self.nudge_text = result["nudge_text"]
        self.reply_limit = result.get("reply_limit")
        if self.reply_limit is not None:
            self.deadline = time.monotonic() + result["seconds_remaining"]
        return content, result

    async def _handle_generating_state(self, agent_data, sampling_params, ignore_termination=False):
        if self.reply_limit is not None and (
            agent_data.assistant_turns >= self.reply_limit or time.monotonic() >= self.deadline
        ):
            self.budget_reason = "turn_limit" if agent_data.assistant_turns >= self.reply_limit else "time_limit"
            self.end_reason = EndReason.BUDGET
            return AgentState.TERMINATED
        state = await super()._handle_generating_state(agent_data, sampling_params, ignore_termination)
        self.model_turns = agent_data.assistant_turns
        return state

    def _prompt_tool_schemas(self, agent_data):
        return self.tool_parser.schemas

    async def _log_turn(self, agent_data):
        if self.prism_scene is not None:
            end = len(agent_data.response_mask)
            self.prism_turns.append({
                **self.prism_scene,
                "start": end - len(agent_data.response_ids), "end": end,
                "steps": 0, "code_error": False, "physical_anomaly": False,
                "called_finish": False, "query_sig": [],
            })
        await super()._log_turn(agent_data)

    async def _handle_missing_call(self, agent_data):
        if self.prism_turns:
            turn = self.prism_turns[-1]
            turn["code_error"] = True
            if has_tool_markup(decode_reply(self.tokenizer, agent_data.response_ids)):
                turn["error_spans"] = []
                turn["unlocalized_code_errors"] = 1
        if self.nudges_left:
            self.nudges_left -= 1
            return await self._resume_generating(agent_data, {"role": "user", "content": self.nudge_text})
        return await super()._handle_missing_call(agent_data)

    def _build_assistant_message(self, content, agent_data):
        # The calls run sequentially on one robot, including when a reply contains several.
        message = {"role": "assistant", "content": content or ""}
        calls = []
        for index, call in enumerate(agent_data.tool_calls):
            if not call.tool_call_id:
                call.tool_call_id = f"call_{agent_data.assistant_turns}_{index}"
            try:
                arguments = json.loads(call.arguments)
            except ValueError:
                arguments = {}
            calls.append({
                "id": call.tool_call_id,
                "type": "function",
                "function": {"name": call.name, "arguments": arguments if isinstance(arguments, dict) else {}},
            })
        if calls:
            message["tool_calls"] = calls
        return message

    async def _handle_processing_tools_state(self, agent_data):
        feedback = []
        pictures = []
        failures = []
        with simple_timer("tool_calls", agent_data.metrics):
            for index, call in enumerate(agent_data.tool_calls):
                try:
                    action = {"name": call.name, "arguments": json.loads(call.arguments)}
                    if self.reply_limit is None:
                        content, result = await self.tool.step(self.episode, action)
                    else:
                        content, result = await self.tool.step(
                            self.episode, action, reply_number=agent_data.assistant_turns
                        )
                except (json.JSONDecodeError, InvalidAction) as exc:
                    text = str(exc)
                    self.action_errors.append({"turn": agent_data.assistant_turns, "error": text[:240]})
                    if self.prism_turns:
                        failures.append((index, None, None))
                else:
                    self.episode.update(result)
                    if self.prism_turns:
                        telemetry = result["prism_turn"]
                        self._record_prism_action(telemetry)
                        if telemetry["code_error"]:
                            line = telemetry["err_line"]
                            failures.append((index, line if telemetry["valid_prefix"] else None, line))
                    if self.episode.done:
                        break
                    text = content[0]["text"]
                    pictures.extend(content[1:])
                feedback.append({"role": "tool", "tool_call_id": call.tool_call_id, "content": text})
        if failures:
            self._record_prism_errors(agent_data, failures)
        if self.episode.done:
            self.end_reason = EndReason.ENV
            return AgentState.TERMINATED
        if pictures:
            # Each simulator picture is a caption/image pair. Match the harness window per reply.
            intro = {"type": "text", "text": "Pictures from robot.look() in this turn:"}
            feedback.append({"role": "user", "content": [intro, *pictures[-16:]]})
        return await self._resume_generating(agent_data, *feedback)


    def _record_prism_action(self, telemetry):
        turn = self.prism_turns[-1]
        for field in ("goal_truth", "acquired", "moved", "targets", "official_goal"):
            self.prism_scene[field] = telemetry[field]
            turn[field] = telemetry[field]
        turn["steps"] += telemetry["steps"]
        for field in ("blocked", "dropped", "empty_grasp", "physical_anomaly", "called_finish"):
            turn[field] = turn.get(field, False) or telemetry[field]
        turn["query_sig"] = (
            turn["query_sig"] + telemetry["query_sig"] if turn["steps"] == 0 else []
        )

    def _record_prism_errors(self, agent_data, failures):
        turn = self.prism_turns[-1]
        turn["code_error"] = True
        turn["err_line"] = failures[0][2]
        spans, unlocalized = failed_tool_spans(
            self.tokenizer, agent_data.response_ids, agent_data.tool_calls,
            [(index, line) for index, line, _ in failures], self.tool_parser.extract_text,
        )
        turn["error_spans"] = [(turn["start"] + a, turn["start"] + b) for a, b in spans]
        turn["unlocalized_code_errors"] = unlocalized
