"""PRISM's deterministic episode, stage, request and token credit assignment."""

import math
import re
from collections import defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class PrismOptions:
    enable_stage_gating: bool = True
    enable_request_routing: bool = True
    enable_quality_margin: bool = True
    enable_fifo_replay: bool = True
    const_length_norm: int | None = None
    overlong_filtering: bool = False

    @classmethod
    def from_config(cls, config):
        return cls(**dict(config))

    def __post_init__(self):
        if self.const_length_norm is not None or self.overlong_filtering:
            raise ValueError("Pure PRISM requires token mean and no overlong filtering")


def coarse_ro_sig(query):
    # Harness args are display strings; never evaluate model code.
    pairs = set()
    for tool, args in query:
        tool = str(tool).strip().casefold()
        raw = str(args).strip().casefold()
        quoted = [s for s in re.findall(r"""['"]([^'"]+)['"]""", raw) if any(c.isalpha() for c in s)]
        if tool == "find" and len(quoted) >= 2:
            target = f"{quoted[0]} {quoted[1]}"
        else:
            target = quoted[0] if quoted else ""
        if not target and raw and raw[0].isalpha() and "=" not in raw.split(",")[0]:
            target = raw.split(",")[0]
        pairs.add((tool, " ".join(target.split())))
    return tuple(sorted(pairs))


def goal_dependencies(goals):
    """Infer mechanism/placement ordering from the objects named by BDDL."""
    dependencies = [set() for _ in goals]
    for idx, (predicate, obj, *_) in enumerate(goals):
        if predicate not in {"open", "close", "turnon"}:
            continue
        for place, (relation, _, *targets) in enumerate(goals):
            if relation not in {"in", "on"} or not targets:
                continue
            target = targets[0]
            if target != obj and not target.startswith(f"{obj}_"):
                continue
            if predicate == "close":
                dependencies[idx].add(place)
            else:
                dependencies[place].add(idx)
    return dependencies


def compile_stages(trajectory):
    """Return stage pass flags and the stage assigned to each assistant turn."""
    goals = trajectory["goals"]
    turns = trajectory["turns"]
    if not goals:
        raise ValueError("PRISM expects at least one LIBERO goal")
    count = len(goals)
    n_stages = 3 if count == 1 else 2 * count
    passed = [False] * n_stages
    assigned = []
    dependencies = goal_dependencies(goals)
    stage = 0
    for index, turn in enumerate(turns):
        truth = turn["goal_truth"]
        acquired = turn["acquired"]
        moved = turn["moved"]
        if not len(truth) == len(acquired) == len(moved) == count:
            raise ValueError("PRISM turn telemetry does not match BDDL goal count")
        matching = {i for i, value in enumerate(truth) if value}
        completed = {i for i in matching if dependencies[i] <= matching}
        active = {i for i in range(count) if dependencies[i] <= matching and (acquired[i] or truth[i])}
        terminal = index == len(turns) - 1 and trajectory["success"]

        start_stage = stage
        while stage < n_stages:
            if stage == n_stages - 1:
                reached = terminal
            elif count == 1:
                reached = acquired[0] if stage == 0 else moved[0]
            elif stage % 2 == 0:
                reached = len(completed | active) >= stage // 2 + 1
            else:
                reached = len(completed) >= stage // 2 + 1
            # Official success can skip a heuristic milestone, e.g. an object slid into its goal.
            if not reached and not terminal:
                break
            passed[stage] = True
            stage += 1
        assigned.append(min(start_stage, n_stages - 1))
        if stage > start_stage:
            assigned[index] = stage - 1
    return passed, assigned


def episode_scores(group, options):
    success = [row["success"] for row in group]
    if not options.enable_quality_margin or sum(success) * 2 < len(group):
        return [float(value) for value in success]
    minimum = min(len(row["turns"]) for row in group if row["success"])
    scores = []
    for row in group:
        turns = row["turns"]
        penalty = (
            0.04 * sum(turn["code_error"] for turn in turns)
            + 0.03 * sum(turn["physical_anomaly"] for turn in turns)
            + 0.005 * (len(turns) - minimum)
        )
        scores.append(1.0 - min(0.25, penalty) - 0.05 * (not row["called_finish"]) if row["success"] else 0.0)
    return scores


def stage_advantages(stages, enable):
    pass_flags = [row[0] for row in stages]
    count = len(pass_flags[0])
    scores = [[0.0] * count for _ in stages]
    if not enable:
        return scores
    for k in range(count):
        entrants = [i for i, passed in enumerate(pass_flags) if k == 0 or passed[k - 1]]
        n = len(entrants)
        if n >= 2:
            vals = [float(pass_flags[i][k]) for i in entrants]
            mean = sum(vals) / n
            if 0.0 < mean < 1.0:
                std = math.sqrt(sum((v - mean) ** 2 for v in vals) / (n - 1))
                for i, v in zip(entrants, vals, strict=True):
                    scores[i][k] = (v - mean) / (std + 1e-6)
    return scores


def group_advantages(group, options):
    """Return each turn's (route, assigned token intervals, advantage) and group diagnostics."""
    if not group or any(row["goals"] != group[0]["goals"] for row in group):
        raise ValueError("Expected a nonempty group from the same LIBERO task")
    group = [dict(x, success=False) if x.get("truncated") else x for x in group]
    stages = [compile_stages(row) for row in group]
    stage_scores = stage_advantages(stages, options.enable_stage_gating)
    quality = episode_scores(group, options)
    quality_mean = sum(quality) / len(group)
    directions = []
    for row, (_, assignments), scores, score in zip(group, stages, stage_scores, quality, strict=True):
        ep = score - quality_mean
        routings = []
        seen = defaultdict(set)
        counts = defaultdict(int)
        total_ro = 0
        for turn, stage in zip(row["turns"], assignments, strict=True):
            stage_score = scores[stage]
            value = stage_score
            end = turn["end"]
            spans = ((turn["start"], end),)
            query = turn.get("query_sig")
            route = "normal"
            if options.enable_request_routing:
                if turn["code_error"]:
                    route = "code_error"
                    if "error_spans" in turn:
                        spans = tuple(turn["error_spans"])
                    else:
                        # Older queued/replayed trajectories carry only a suffix start.
                        spans = ((turn.get("error_start", turn["start"]), end),)
                    value = -0.15
                elif turn["steps"] == 0 and not turn.get("called_finish", False):
                    route = "read_only"
                    counts[stage] += 1
                    total_ro += 1
                    query = query or []
                    sig = coarse_ro_sig(query)
                    repeated = any(pair in seen[stage] for pair in sig)
                    seen[stage].update(sig)
                    excess = counts[stage] > 1 or total_ro > 3 or len(query) > 4 or repeated
                    if excess:
                        value = (stage_score if stage_score < 0 else -0.05) + 0.20 * min(0.0, ep)
                    else:
                        value = 0.0
                elif turn["steps"] > 0 and turn["physical_anomaly"]:
                    route = "physical_anomaly"
                    value = (1.2 * stage_score if stage_score < 0 else -0.05) + 0.20 * min(0.0, ep)
            if route == "normal":
                value += 0.20 * ep
            routings.append((route, spans, value))
        directions.append(routings)
    stage_signal = any(any(values) for values in stage_scores)
    quality_signal = any(score != quality[0] for score in quality)
    return directions, stage_signal, quality_signal


def has_training_signal(directions):
    return any(value != 0.0 and any(start < end for start, end in spans)
               for row in directions for _, spans, value in row)


def fill_token_advantages(output, mask, turns, directions):
    """Check the exact assistant span partition before writing masked advantages."""
    covered = mask.new_zeros(mask.shape)
    last_end = 0
    for turn, (_, spans, value) in zip(turns, directions, strict=True):
        begin, end = turn["start"], turn["end"]
        if not last_end <= begin <= end <= len(mask):
            raise ValueError(f"Invalid PRISM turn {(begin, end)} for response of length {len(mask)}")
        covered[begin:end] = 1
        previous = begin
        for lo, hi in spans:
            if not previous <= lo <= hi <= end:
                raise ValueError(f"Invalid PRISM advantage span {(lo, hi)} inside turn {(begin, end)}")
            output[lo:hi] = value
            previous = hi
        last_end = end
    if not covered.equal(mask):
        raise ValueError("PRISM assistant spans do not exactly cover response_mask")


def center_positive(advantages, masks, indices, directions):
    """Clamp group-level positive active-token sum while keeping code_error and neutral read_only spans invariant."""
    import torch

    eligible = []
    for i, routing in zip(indices, directions, strict=True):
        valid = (masks[i] == 1)
        for route, spans, value in routing:
            if route == "code_error" or (route == "read_only" and value == 0.0):
                for lo, hi in spans:
                    valid[lo:hi] = False
        eligible.append((advantages[i], valid))
    count = sum(valid.sum() for _, valid in eligible)
    total = sum((adv * valid).sum(dtype=torch.float64) for adv, valid in eligible)
    shift = (total / count.clamp_min(1)).clamp_min(0)
    for adv, valid in eligible:
        adv.sub_(valid * shift.to(adv.dtype))
