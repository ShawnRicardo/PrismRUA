"""Generate one observation-only tool call from the SFT policy on a real LIBERO frame."""
import ast
import json
import os
import re
from pathlib import Path

import torch
from PIL import Image
from rua_harness.runtime.card import system_prompt
from rua_harness.runtime.episode import TOOLS
from transformers import AutoModelForImageTextToText, AutoProcessor

out = Path(os.environ["WORK_DIR"]) / "runs" / "smoke"
state = json.loads((out / "libero.json").read_text())
checkpoint = os.environ["MODEL"]
device = os.getenv("RUA_CHECK_DEVICE", "cpu")
torch.set_num_threads(int(os.getenv("RUA_CPU_THREADS", "12")))
processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(
    checkpoint, device_map=device, dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
).eval()

prompt = [
    {"role": "system", "content": system_prompt("libero_concise/source")},
    {"role": "user", "content": [
        {"type": "image", "image": Image.open(out / "agentview.png").convert("RGB")},
        {"type": "text", "text": state["instruction"] + "\nFor this setup check, first inspect and print the current robot state. Use one Python tool call without moving the robot."},
    ]},
]
inputs = processor.apply_chat_template(
    prompt, tools=TOOLS, tokenize=True, add_generation_prompt=True, enable_thinking=False,
    return_dict=True, return_tensors="pt"
).to(model.device)
with torch.inference_mode():
    ids = model.generate(**inputs, do_sample=False, max_new_tokens=int(os.getenv("RUA_CHECK_TOKENS", "128")))
new_ids = ids[0, inputs.input_ids.size(1):]
answer = processor.decode(new_ids, skip_special_tokens=False)
call = re.search(r"<tool_call>\s*<function=python>\s*<parameter=code>(.*?)</parameter>\s*</function>\s*</tool_call>", answer, re.S)
if not call:
    raise ValueError(f"Expected a complete native Python tool call, got {answer!r}")
code = call.group(1).strip()
ast.parse(code)
report = {
    "checkpoint": checkpoint, "device": str(model.device), "task": state["task"],
    "input_tokens": inputs.input_ids.size(1), "generated_tokens": len(new_ids),
    "tool": "python", "code": code, "response": answer,
}
(out / "policy.json").write_text(json.dumps(report, indent=2) + "\n")
print(json.dumps(report))
