"""Summarize measured two-node PRISM or GRPO updates, with an explicit 2-update smoke acceptance gate."""
import argparse
from bisect import bisect_right
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import re

SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")
STAGES = ("sample", "pause", "update", "sync", "ready")


def rows(file):
    if file.is_file():
        for line in file.read_text().splitlines():
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                # The writer may still be appending the last line.
                continue


def load(path):
    return json.loads(path.read_text()) if path.is_file() else {}


def memory_by_phase(run, events):
    stamps = [event["epoch_s"] for event in events]
    samples = {}
    for rank in (0, 1):
        file = run / f"gpu{rank}_prism.csv"
        if not file.is_file():
            continue
        with file.open() as stream:
            for row in csv.reader(stream, skipinitialspace=True):
                try:
                    date, gpu, used, _, util = row
                    stamp = datetime.fromisoformat(date.replace("/", "-")).replace(tzinfo=timezone.utc).timestamp()
                    i = bisect_right(stamps, stamp) - 1
                    if i < 0 or events[i]["phase"] not in STAGES[:-1]:
                        continue
                    key = events[i]["step"], events[i]["phase"]
                    device = f"node{rank}/gpu{gpu}"
                    dev = samples.setdefault(key, {}).setdefault(device, {"peak_mib": 0, "util_sum": 0, "n": 0})
                    dev["peak_mib"] = max(dev["peak_mib"], int(used))
                    dev["util_sum"] += int(util)
                    dev["n"] += 1
                except ValueError:
                    continue
    return samples


def show(value, percent=False):
    if value is None:
        return "—"
    return f"{100 * value:.1f}%" if percent else f"{value:.5g}" if isinstance(value, float) else str(value)


def summarize(run, require_smoke):
    preflights = [load(run / f"node{rank}_prism.json") for rank in (0, 1)]
    settings = load(run / "launch-settings_prism.json")
    updates = {}
    for path in sorted(run.glob("metrics_*.jsonl")):
        for row in rows(path):
            if row.get("step", 0) > 0 and "timing_s/step" in row.get("data", {}):
                updates[row["step"]] = row["data"]
    events = sorted(rows(run / "phases.jsonl"), key=lambda row: row["epoch_s"])
    gpu_samples = memory_by_phase(run, events)
    steps = sorted(updates)
    ckpts = sorted(p for p in (run / "ckpt").glob("global_step_*") if p.is_dir())
    gpu_count = settings.get("gpu_count", 16)
    estimator = settings.get("estimator", "prism").upper()
    profile = settings.get("prism_profile", "core")
    out = [f"# {gpu_count}×L20 LIBERO {estimator} ({profile})", "", f"- 运行目录 `{run}`",
           f"- 节点预检 {sum(bool(node) for node in preflights)}/2",
           f"- 已落盘完整更新 {len(steps)}",
           f"- Checkpoint 目录 {', '.join(p.name for p in ckpts) or '待落盘'}", ""]
    for preflight in filter(None, preflights):
        out += [f"节点 `{preflight['host']}`，CPU affinity {preflight['available_cpu_affinity']}，"
                f"CPU quota `{preflight['cpu_quota']}`，主机内存 "
                f"{preflight['host_memory_kib']/1024**2:.1f} GiB，容器内存上限 "
                f"`{preflight['cgroup_memory_limits_bytes']}`。",
                f"{len(preflight['gpu'])} 卡 FA2 BF16 head_dim=256 和 FLA Gated DeltaNet 前反向通过。"
                f"四套件双相机 reset/step 通过。总预检 {preflight['preflight_seconds']:.1f} s。", ""]
    if settings:
        out += ["启动参数", "", "```json", json.dumps(settings, indent=2), "```", ""]
    out += ["## 每步训练及采样", "",
            "成功率和零方差丢弃率以本次更新前新判定的完整组为分母，包含全 0 和全 1 组。"
            "物理步与回复轮数覆盖这些组中的完整轨迹。组过滤与初态跳采分别记录。", "",
            "| Update | Suite | 判定组 | 成功率 | 零方差丢弃率 | 平均回复轮数 | 仿真步数 |",
            "|---:|---|---:|---:|---:|---:|---:|"]
    for step in steps:
        metric = updates[step]
        totals = dict(groups=0, passes=0., rejected=0., trajectories=0, turns=0., sim_steps=0)
        for suite in SUITES:
            fields = {k.split("/")[-1]: v for k, v in metric.items() if f"/libero_suite/{suite}/" in k}
            out.append(f"| {step} | {suite} | {show(fields.get('groups'))} | "
                       f"{show(fields.get('success_rate'), True)} | {show(fields.get('zero_variance_drop_rate'), True)} | "
                       f"{show(fields.get('mean_reply_turns'))} | {show(fields.get('sim_steps'))} |")
            if fields:
                totals["groups"] += fields["groups"]
                totals["passes"] += fields["groups"] * fields["success_rate"]
                totals["rejected"] += fields["groups"] * fields["zero_variance_drop_rate"]
                totals["trajectories"] += fields["trajectories"]
                totals["turns"] += fields["trajectories"] * fields["mean_reply_turns"]
                totals["sim_steps"] += fields["sim_steps"]
        groups, trajectories = totals["groups"], totals["trajectories"]
        if groups:
            out.append(f"| {step} | all | {groups} | {show(totals['passes']/groups, True)} | "
                       f"{show(totals['rejected']/groups, True)} | "
                       f"{show(totals['turns']/trajectories)} | {totals['sim_steps']} |")
    out += ["", "## 计时与 GPU 采样", "",
            "显存值为 1 Hz 采样峰值。GPU 利用率是相应阶段采样平均值。"
            "Actor update 与 weights sync 使用 trainer 计时。", "",
            "| Update | Actor PG loss | Step 秒 | 采样墙钟秒 | Actor update 秒 | Weight sync 秒 | 保存秒 | 阶段 | GPU 峰值 MiB / 平均利用率 |",
            "|---:|---:|---:|---:|---:|---:|---:|---|---|"]
    spans = {(event["step"], event["phase"]): event["epoch_s"] for event in events}
    for step in steps:
        metric = updates[step]
        sample = spans.get((step, "sample"))
        pause = spans.get((step, "pause"))
        sample_s = pause - sample if pause is not None and sample is not None else None
        for phase in STAGES[:-1]:
            device = gpu_samples.get((step, phase), {})
            peaks = ", ".join(f"{gpu}={d['peak_mib']}/{d['util_sum']/d['n']:.0f}%"
                              for gpu, d in sorted(device.items()))
            timing = [metric.get("actor/pg_loss"), metric.get("timing_s/step"), sample_s, metric.get("timing_s/update_actor"),
                      metric.get("timing_s/update_weights"), metric.get("timing_s/save_checkpoint")]
            out.append(f"| {step} | " + " | ".join(map(show, timing)) + f" | {phase} | {peaks or '—'} |")
    report = run / "SETUP_AND_STATUS_prism.md"
    out += ["", "## 查看", "", "```bash",
            f'tail -f "{run}/train.log" "{run}/progress.log"',
            f'bash scripts/formal16/run_prism.sh "{run}" status',
            "```", ""]
    report.write_text("\n".join(out) + "\n")
    print(f"{report}  completed_updates={len(steps)}")
    if require_smoke:
        if steps != [1, 2] or not all(preflights):
            raise ValueError("smoke requires the completed node preflight and exactly updates 1 and 2")
        for step in steps:
            metric = updates[step]
            losses = {k: v for k, v in metric.items() if k.startswith("actor/") and "loss" in k}
            if not losses or any(not isinstance(v, (int, float)) or not math.isfinite(v) for v in losses.values()):
                raise ValueError(f"step {step}: actor loss missing or nonfinite: {losses}")
            if not all((step, phase) in spans for phase in STAGES) or not metric.get("timing_s/update_weights"):
                raise ValueError(f"step {step}: complete weight-sync span missing")
            if not any("/libero_suite/" in k and k.endswith("/groups") for k in metric):
                raise ValueError(f"step {step}: suite outcome telemetry missing")
            ckpt = run/"ckpt"/f"global_step_{step}"/"actor"
            # FSDP2 hybrid mesh saves replicated shards once, rank-local state on every rank.
            fsdp=int(settings["FSDP"])
            info=load(ckpt/"fsdp_config.json")
            if info.get("world_size") != gpu_count or info.get("FSDP_version") != 2 or gpu_count % fsdp:
                raise ValueError("incompatible checkpoint mesh")
            for kind,n in (("model",fsdp),("optim",fsdp),("extra_state",gpu_count)):
                expected={ckpt/f"{kind}_world_size_{gpu_count}_rank_{i}.pt" for i in range(n)}
                if set(ckpt.glob(kind+"_world_size_*_rank_*.pt")) != expected or not all(f.stat().st_size for f in expected):
                    raise ValueError(f"step {step}: missing or unexpected {kind} checkpoint shards at {ckpt}")
        print(f"Smoke accepted: 2 finite updates, weight sync, suite metrics, and {fsdp}+{fsdp}+{gpu_count} checkpoint shards per update.")


def classify_oom(run):
    log = run / "driver.log"
    if not log.is_file():
        return "no-retry"
    tail = log.read_text(errors="replace").splitlines()[-400:]
    cuda_oom = re.compile(r"CUDA out of memory|torch\.OutOfMemoryError: CUDA error: out of memory", re.I)
    if not any(cuda_oom.search(line) for line in tail):
        return "no-retry"
    events = list(rows(run / "phases.jsonl"))
    phase = events[-1]["phase"] if events else None
    if phase in ("sample", "pause"):
        return "rollout"
    if phase == "update":
        return "actor"
    if phase == "sync":
        return "sync"
    if phase is None and re.search(r"vllm|sam3", "\n".join(tail[-80:]), re.I):
        return "rollout"
    return "no-retry"


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("run", type=Path)
    p.add_argument("--require-smoke", action="store_true")
    p.add_argument("--classify-oom", action="store_true")
    args = p.parse_args()
    if args.classify_oom:
        print(classify_oom(args.run))
    else:
        summarize(args.run, args.require_smoke)
