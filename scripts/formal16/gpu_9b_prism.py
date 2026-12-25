"""Check GPU availability without creating a CUDA context. Print policy GPUs and SAM3 GPU."""
import argparse
import csv
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

def query(field, columns):
    out = subprocess.check_output(["nvidia-smi", f"--query-{field}={columns}",
                                   "--format=csv,noheader,nounits"], text=True)
    return list(csv.reader(out.splitlines(), skipinitialspace=True))

def snapshot():
    processes = query("compute-apps", "gpu_uuid,pid")
    return [{"index": int(i), "uuid": uuid, "name": name, "free_mib": int(free),
             "total_mib": int(total), "util_pct": int(use),
             "processes": sum(row[0] == uuid for row in processes)}
            for i, uuid, name, free, total, use in query("gpu", "index,uuid,name,memory.free,memory.total,utilization.gpu")]

p = argparse.ArgumentParser()
p.add_argument("--log", type=Path, required=True)
p.add_argument("--gpu", choices=("l20","a800"), required=True)
p.add_argument("--train", action="store_true")
p.add_argument("--count", type=int, choices=(4, 8), default=4)
p.add_argument("--external-sam", action="store_true")
p.add_argument("--require-split", action="store_true")
args = p.parse_args()
visible = os.environ.get("CUDA_VISIBLE_DEVICES")
allowed = None if visible is None else set(visible.split(","))
shared = (os.environ.get("RUA9B_SHARED_L20_POOL") == "1" and args.gpu == "l20" and allowed and args.require_split)
samples = [snapshot()]
for _ in range(4 if shared else 1):
    time.sleep(2)
    samples.append(snapshot())
args.log.parent.mkdir(parents=True, exist_ok=True)
with args.log.open("a") as out:
    print(json.dumps({"utc": datetime.now(timezone.utc).isoformat(), "samples": samples}), file=out)

def eligible(card):
    return ((allowed is None or str(card["index"]) in allowed or card["uuid"] in allowed)
            and args.gpu.upper() in card["name"].upper() and (shared or card["processes"] == 0) and card["util_pct"] < (20 if shared else 10))

cards = []
for card in samples[-1]:
    history = [a for sample in samples for a in sample if a["uuid"] == card["uuid"]]
    if len(history) == len(samples) and all(eligible(a) for a in history):
        cards.append({**card, "free_mib": min(a["free_mib"] for a in history),
                      "mean_util": sum(a["util_pct"] for a in history) / len(history)})
cards.sort(key=lambda c: (c["processes"] != 0, -c["free_mib"], c["mean_util"]))
# The thresholds leave room for CUDA contexts and the private vLLM engine's configured memory fraction.
if args.train:
    # Reserve an idle L20 allocation. Keep the A800 threshold for the generic admission branch.
    cards = [c for c in cards if c["free_mib"] >= (0.90 * c["total_mib"] if args.gpu == "l20" else 70000)]
    if len(cards) >= args.count:
        selected = cards[:args.count]
        print(",".join(str(c["index"]) for c in selected), selected[-1]["index"])
        sys.exit(0)
else:
    for card in cards:
        if card["free_mib"] < int(card["total_mib"] * 0.68) + 2048:
            continue
        other = next((c for c in cards if c != card and c["free_mib"] >= 8192), None)
        can_share = not args.require_split and card["free_mib"] >= int(card["total_mib"] * 0.68) + 10240
        if other or args.external_sam or can_share:
            print(card["index"], (other or card)["index"])
            sys.exit(0)
print("GPU admission blocked: no suitable idle allocation. See " + str(args.log), file=sys.stderr)
sys.exit(75)
