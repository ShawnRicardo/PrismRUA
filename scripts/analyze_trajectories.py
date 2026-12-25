"""Join scored native rollouts to simulator results and per-cell diagnostics."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import re
from statistics import mean, median

EXPECTED = {(task, trial) for task in range(10) for trial in (40, 41, 42)}
PILOT = (0, 40)
ARM = re.compile(r"arm cannot get there|motion stalled|\bstalled\b|unreachable", re.I)
GRIP = re.compile(r"grasp fail|failed to grasp|did not grasp|nothing (?:was )?grasped|holding\s*[=:]\s*false", re.I)

# Native measure() pretty-prints a Thing with an explicit detection status.
MEASUREMENT = re.compile(r"^Thing(?:#\d+)? '([^'\n]+)'\s+(NOT FOUND:.*|center \(.*)$", re.M)

def lines(path):
    if path.is_file():
        for line in path.read_text().splitlines():
            if line.strip():
                yield json.loads(line)

def identity(env):
    if env["suite"] != "libero_10":
        raise ValueError("unexpected suite")
    return int(env["task_id"]), int(env["trial_id"])

def signals(cells):
    found = []
    previous_motion_turns = {}
    last_empty_query = None
    missing_measurements = {}
    for c in cells:
        turn = int(c["turn"])
        err = c.get("error")
        # LIBERO ends a running cell by raising this sentinel at the physical horizon.
        # The accepted result.json records the terminal outcome separately.
        if err and re.search(r"(?:^|\n)(?:[\w.]+\.)?EpisodeOver:", str(err)):
            err = None
        if err:
            found.append({"kind":"python_or_tool_error", "turn":turn, "evidence":str(err)[-220:]})
        errors = [str(call["error"]) for call in c.get("calls",[]) if call.get("error")]
        for message in errors:
            found.append({"kind":"robot_tool_error","turn":turn,"evidence":message[:220]})
        output = " ".join([str(c.get("output", "")),str(err or ""),*errors])
        if any(call.get("name") == "measure" for call in c.get("calls", [])):
            for measurement in MEASUREMENT.finditer(str(c.get("output", ""))):
                label, status = measurement.groups()
                if status.startswith("center"):
                    missing_measurements.pop(label, None)
                    continue
                evidence = {"turn": turn, "evidence": measurement.group(0)[:220]}
                found.append({"kind": "measure_not_found", **evidence})
                earlier = missing_measurements.get(label)
                if earlier is not None and earlier < turn:
                    found.append({"kind": "repeated_measure_not_found", "previous_turn": earlier, **evidence})
                missing_measurements[label] = turn
        for tag, pattern in (("motion_blocked", r"^Move(?: [^:\n]+)?: BLOCKED[^\n]*"),
                             ("object_slip", r"what (?:they|it) held slipped[^\n]*|^Move(?: [^:\n]+)?: DROPPED[^\n]*")):
            hit = re.search(pattern, str(c.get("output", "")), re.I | re.M)
            if hit:
                found.append({"kind": tag, "turn": turn, "evidence": hit.group(0)[:220]})
        structured = []
        for call in c.get("calls", []):
            name, args = call.get("name"), str(call.get("args",""))
            if name == "find" and "mask_count" in call:
                if call["mask_count"] == 0:
                    evidence = f"find({args}) returned 0 masks"
                    found.append({"kind":"sam3_empty_detection","turn":turn,"evidence":evidence})
                    if last_empty_query and last_empty_query[0] == args and last_empty_query[1] < turn:
                        found.append({"kind":"repeated_sam3_empty_detection","turn":turn,
                                      "previous_turn":last_empty_query[1],"evidence":evidence})
                    last_empty_query = (args,turn)
                else:
                    last_empty_query = None
            if (name=="gripper" and call.get("holding") is False and
                    call.get("gripper_goal") is not None and call["gripper_goal"]<=0.05):
                structured.append(("grasp","gripper closed empty"))
            elif name in ("goto","arc") and call.get("reached") is False and not call.get("dry_run"):
                structured.append(("arm_motion",f"{name} did not reach its target"))
        # A negative holding observation is relevant only when the cell actually tries to grasp.
        recorded_moves = any("reached" in call for call in c.get("calls", []))
        recorded_grips = any("gripper_goal" in call for call in c.get("calls", []))
        motion = None
        for pattern, tag in [(ARM, "arm_motion"), (GRIP, "grasp")]:
            if (tag == "arm_motion" and recorded_moves) or (tag == "grasp" and recorded_grips):
                continue
            match = pattern.search(output)
            if match and (tag != "grasp" or "holding" not in match[0].lower() or
                          re.search(r"""close_gripper|\.close\(|\.grasp\(|gripper\(\s*['"]close['"]|grip\s*=\s*['"]close['"]""", c.get("code",""), re.I)):
                motion = tag
                break
        if motion:
            structured.append((motion,match[0]))
        for motion, excerpt in dict.fromkeys(structured):
            found.append({"kind":motion, "turn":turn, "evidence":excerpt})
            previous_turn = previous_motion_turns.get(motion)
            if previous_turn is not None and previous_turn < turn:
                found.append({"kind":"repeated_"+motion, "turn":turn, "previous_turn":previous_turn,
                              "evidence":excerpt})
        previous_motion_turns = {motion: turn for motion, _ in structured}
    return found

def retry_candidate(evidence):
    """First reply in a pair of observed failures separated by at most one other reply."""
    pairs = []
    last_error = {}
    for event in sorted(evidence, key=lambda e: e["turn"]):
        kind, turn = event["kind"], event["turn"]
        if kind in ("python_or_tool_error", "robot_tool_error", "invalid_tool_call"):
            signature = (kind, event["evidence"].strip())
            previous = last_error.get(signature)
            last_error[signature] = turn
        else:
            previous = event.get("previous_turn")
        if previous is not None and 1 <= turn - previous <= 2:
            pairs.append({"turn": previous, "confirmed_turn": turn, "kind": kind,
                          "evidence": event["evidence"]})
    return min(pairs, key=lambda x: (x["turn"], x["confirmed_turn"])) if pairs else None

def read_episode(row, phase):
    extra = row["extra_fields"]
    if isinstance(extra, str):
        extra = json.loads(extra)
    ep, diag = extra["episode"], extra["rua_diagnostics"]
    key = identity(ep["env"])
    record = Path(diag["record_dir"]).resolve()
    if not record.is_relative_to(phase.resolve()):
        raise ValueError(f"record outside {phase}: {record}")
    result = json.loads((record/"result.json").read_text())
    if identity(result) != key:
        raise ValueError(f"record identity mismatch: {record}")
    cells = list(lines(record/"cells.jsonl"))
    verdict = result.get("verdict") or {}
    score = row["score"]
    if score not in (0,1) or bool(score) != ep["success"]:
        raise ValueError(f"invalid or inconsistent outcome score for {key}")
    if result.get("infrastructure_error") or verdict.get("failure"):
        raise ValueError(f"infrastructure failure in scored sample {key}")
    if bool(verdict.get("success")) != bool(score) and (ep["done"] or score):
        raise ValueError(f"simulator verdict disagrees with score for {key}")
    turns, wall = diag["assistant_turns"], diag["wall_s"]
    if not isinstance(turns, int) or turns < 0 or not isfinite(wall) or wall < 0:
        raise ValueError(f"invalid timing or reply count for {key}")
    if result.get("outcome")=="cell" and not cells:
        raise ValueError(f"missing recorded cells for {key}")
    step, limit = result.get("step"), result.get("step_limit")
    reason = diag["end_reason"]
    if score:
        end = "success"
    elif step is not None and limit is not None and step >= limit:
        end = "physics_step_limit"
    elif result.get("outcome") in ("time_limit","turn_limit","finish"):
        end = result["outcome"]
    else:
        end = {"budget":"token_budget", "parse":"invalid_or_missing_tool_call",
               "time_limit":"time_limit","turn_limit":"turn_limit"}.get(reason,"unknown")
    evidence = signals(cells)
    evidence.extend({"kind":"invalid_tool_call","turn":entry["turn"],"evidence":entry["error"]}
                    for entry in diag.get("action_errors", []))
    return key, {"task":key[0], "seed":key[1], "success":bool(score), "turns":turns, "wall_s":wall,
                 "step":step,"step_limit":limit,"termination":end,"end_turn":turns,
                 "first_signal_turn":min((x["turn"] for x in evidence), default=None), "signals":evidence,
                 "retry_candidate":retry_candidate(evidence),
                 "cells":len(cells),"record_dir":str(record),"phase":phase.name}

def avg(values):
    return round(mean(values),3) if values else None

def analyze(root):
    records = {}
    errors = []
    seen = set()
    duplicates = set()
    for phase in [root/"pilot",root/"suite"]:
        for row in lines(phase/"val_dumps/eval_0.jsonl"):
            try:
                key, parsed = read_episode(row, phase)
                if key not in EXPECTED or (key == PILOT) != (phase.name == "pilot"):
                    raise ValueError(f"unexpected task/seed or phase: {key}")
                if key in seen:
                    duplicates.add(key)
                    raise ValueError(f"duplicate scored task/seed: {key}")
                seen.add(key)
                records[key] = parsed
            except (OSError, ValueError, KeyError, TypeError) as ex:
                errors.append(str(ex))
    for key in duplicates:
        records.pop(key, None)
    rows = list(records.values())
    failed = [r for r in rows if not r["success"]]
    def outcome(group):
        n = len(group)
        wins = sum(r["success"] for r in group)
        return {"n":n,"successes":wins,"success_rate":wins/n if n else None}
    def timing(group):
        return {"n":len(group),"mean_assistant_turns":avg([x["turns"] for x in group]),
                "mean_wall_s":avg([x["wall_s"] for x in group]),
                "mean_sim_steps":avg([x["step"] for x in group if x["step"] is not None]),
                "sim_steps_n":sum(x["step"] is not None for x in group)}
    def distribution(values):
        return {"n":len(values),"median_turn":median(values) if values else None,
                "histogram":dict(sorted(Counter(values).items()))}
    end_types = sorted({r["termination"] for r in failed})
    signal_types = sorted({s["kind"] for r in failed for s in r["signals"]})
    return {"target":30, "overall":outcome(rows), "per_task":{f"libero_10_t{i}":
            outcome([r for r in rows if r["task"] == i]) for i in range(10)},
            "timing":{"success":timing([r for r in rows if r["success"]]),"failure":timing(failed)},
            "retry_candidate_turns":{
                name:distribution([r["retry_candidate"]["turn"] for r in rows
                                   if r["success"] == positive and r["retry_candidate"] is not None])
                for name, positive in (("success",True),("failure",False))},
            "failure_terminal_turns":{k:distribution([r["end_turn"] for r in failed if r["termination"]==k])
                                      for k in end_types},
            "failure_first_signal_turn":distribution([r["first_signal_turn"] for r in failed if r["first_signal_turn"] is not None]),
            "first_turn_by_failure_signal":{kind:distribution([
                min(s["turn"] for s in r["signals"] if s["kind"]==kind)
                for r in failed if any(s["kind"]==kind for s in r["signals"])]) for kind in signal_types},
            "signal_prevalence_in_failed_episodes":dict(Counter(k for r in failed for k in {s["kind"] for s in r["signals"]})),
            "missing":sorted(EXPECTED-set(records)), "integrity_errors":errors, "episodes":rows}

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("--require-pilot",action="store_true")
    args = p.parse_args()
    report = analyze(args.root)
    if args.require_pilot:
        good = any((row["task"], row["seed"])==PILOT and row["turns"]>=2 and row["cells"]>0 and
                   row["termination"] in ("success","physics_step_limit") for row in report["episodes"])
        if not good or report["integrity_errors"]:
            p.exit(1,"pilot gate: need a joined, multi-turn t0/40 success or physics step-limit record\n")
    else:
        target = args.root/"analysis.json"
        target.write_text(json.dumps(report, ensure_ascii=False, indent=2)+"\n")
        print(json.dumps({k:report[k] for k in ["target","overall","timing","integrity_errors"]}))
        if report["integrity_errors"]:
            p.exit(1,"see analysis.json for invalid records\n")
