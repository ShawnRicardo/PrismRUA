"""CPU-only runtime provenance and SAM3 checkpoint check for the isolated EFS services."""
import json
import os
import subprocess
import sys
import traceback
from pathlib import Path
import sam3
import torch
import torchvision
from sam3.model.data_misc import interpolate
from sam3.model.sam3_image_processor import Sam3Processor
from sam3.model_builder import build_sam3_image_model

work = Path(os.environ["WORK_DIR"])
assert os.environ.get("CUDA_VISIBLE_DEVICES")==""
runtime = work/"envs/9b-runtime"
paths = {}
for name in ("bench-libero","harness","sam3"):
    prefix = subprocess.check_output([runtime/name/"bin/python","-c","import sys; print(sys.base_prefix)"],text=True).strip()
    assert Path(prefix).resolve().is_relative_to(work)
    paths[name]=prefix
for module in (sam3, torch, torchvision):
    assert Path(module.__file__).resolve().is_relative_to(work)
    paths[module.__name__+"_module"]=module.__file__
checkpoint=os.environ["SAM3_CHECKPOINT_PATH"]
state=torch.load(checkpoint,map_location="cpu",weights_only=True,mmap=True)
if isinstance(state.get("model"),dict):
    state=state["model"]
detector=sum(k.startswith("detector.") for k in state)
tracker=sum(k.startswith("tracker.") for k in state)
assert detector and tracker and all(t.device.type=="cpu" for t in state.values() if torch.is_tensor(t))
try:
    model=build_sam3_image_model(device="cpu",checkpoint_path=checkpoint,load_from_HF=False,enable_inst_interactivity=True)
    builder_status=type(model).__name__
except RuntimeError as error:
    frames=traceback.extract_tb(error.__traceback__)
    if "No CUDA GPUs are available" not in str(error) or not any(
            f.filename.endswith("sam3/model/position_encoding.py") and 'device="cuda"' in (f.line or "") for f in frames):
        raise
    builder_status="requires CUDA to precompute position embeddings, even with device=cpu"
out=work/"runs/eval_9b_sft_libero10/runtime-check.json"
out.write_text(json.dumps({"status":"passed","runtime_paths":paths,"sam3_torch":torch.__version__,
                           "sam3_torchvision":torchvision.__version__,"sam3_checkpoint":os.environ["SAM3_CHECKPOINT_PATH"],
                           "checkpoint_load_device":"cpu","detector_state_keys":detector,"tracker_state_keys":tracker,
                           "builder_status":builder_status,"gpu_service":"pending GPU admission"},indent=2)+"\n")
print(out)
