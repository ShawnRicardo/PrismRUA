"""Verify ModelScope bytes and the safetensors name, shape, dtype and offset index."""
import hashlib
import json
import math
import os
import struct
from pathlib import Path
from urllib.request import urlopen
from safetensors import safe_open

repo = "haodong123/Fast-RUA-9B-SFT"
work = Path(os.environ["WORK_DIR"])
folder = work / "models" / repo.split("/")[1]
url = f"https://www.modelscope.cn/api/v1/models/{repo}/repo/files?Recursive=true"
with urlopen(url, timeout=45) as response:
    files = {x["Path"]: x for x in json.load(response)["Data"]["Files"] if x["Type"] == "blob"}

def checked_json(pairs):
    result = dict(pairs)
    if len(pairs) != len(result):
        raise ValueError("duplicate key in JSON object")
    return result

def verify(condition, message):
    if not condition:
        raise ValueError(message)

def read_json(path):
    return json.loads(path.read_bytes(), object_pairs_hook=checked_json)

matches = {}
for name, info in files.items():
    with (folder / name).open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    verify(digest == info["Sha256"] and (folder / name).stat().st_size == info["Size"], f"digest or size: {name}")
    matches[name] = {"sha256": digest, "bytes": info["Size"], "revision": info["Revision"]}

config = read_json(folder / "config.json")
text_config = config["text_config"]
verify(config["architectures"] == ["Qwen3_5ForConditionalGeneration"] and config["model_type"] == "qwen3_5"
       and (text_config["hidden_size"], text_config["num_hidden_layers"], text_config["num_attention_heads"]) ==
       (4096, 32, 16), "unexpected 9B config")

expected = {p for p in files if p.endswith(".safetensors")}
verify(expected and expected == {p.name for p in folder.glob("*.safetensors")}, "weight file set")
mapping, count, payload = {}, 0, 0
for name in sorted(expected):
    path = folder / name
    with path.open("rb") as stream:
        header_bytes = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(header_bytes), object_pairs_hook=checked_json)
    header.pop("__metadata__", None)
    end = 0
    with safe_open(path, framework="pt", device="cpu") as tensors:
        verify(set(tensors.keys()) == set(header), "safetensors names")
        for key, entry in sorted(header.items(), key=lambda item: item[1]["data_offsets"][0]):
            start, stop = entry["data_offsets"]
            view = tensors.get_slice(key)
            verify(key not in mapping and start == end and stop >= start, f"invalid offsets: {key}")
            verify(view.get_dtype() == entry["dtype"] and list(view.get_shape()) == entry["shape"], key)
            mapping[key] = name
            count += math.prod(entry["shape"])
            end = stop
    verify(end + 8 + header_bytes == path.stat().st_size, "incomplete shard")
    payload += end
index_name = "model.safetensors.index.json"
if index_name in files:
    index = read_json(folder / index_name)
    verify(mapping == index["weight_map"] and index["metadata"]["total_size"] == payload, "HF shard index")
else:
    verify(expected == {"model.safetensors"}, "missing index for sharded release")
verify(9_000_000_000 < count < 10_000_000_000, "unexpected stored element count")
report = {"repo": repo, "model_type": config["model_type"], "architectures": config["architectures"],
          "hidden_size": text_config["hidden_size"], "text_layers": text_config["num_hidden_layers"],
          "index": index_name if index_name in files else "embedded safetensors header (single file)",
          "weight_files": sorted(expected), "tensor_count": len(mapping), "stored_elements": count,
          "payload_bytes": payload, "files": matches, "status": "verified"}
out = work / "runs/smoke/weights_9b.json"
out.parent.mkdir(parents=True, exist_ok=True)
temp = out.with_suffix(".tmp")
temp.write_text(json.dumps(report, indent=2) + "\n")
temp.replace(out)
print(out, len(mapping), count)
