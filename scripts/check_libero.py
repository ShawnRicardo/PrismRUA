"""Reset one standard LIBERO-Long task and verify both sensors after one simulator step."""
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image
if os.getenv("RUA_HARNESS_CPU_RENDER") == "1":
    from fast_rua.envs.rua_harness.rendering import select_software_device

    select_software_device()

from rua_harness.benches.libero.profiles import resolve_profile
from rua_harness.benches.libero.sim import LiberoSim, SETTLE_ACTION

task = "libero_10_t0"
seed = 0
out = Path(os.getenv("RUA_SMOKE_DIR", str(Path(os.environ["WORK_DIR"]) / "runs/smoke")))
out.mkdir(parents=True, exist_ok=True)
sim = LiberoSim(task, **resolve_profile("libero", task, seed))
try:
    facts = sim.reset(seed)
    sim.step(np.array(SETTLE_ACTION))
    obs = sim.observe()
    assert obs["step"] == 1
    for cam in ("agentview", "wrist"):
        rgb, depth = obs["images"][cam], obs["depth"][cam]
        assert rgb.shape == (512, 512, 3) and rgb.max() > rgb.min()
        assert np.isfinite(depth).all() and depth.max() > depth.min()
        Image.fromarray(rgb).save(out / (cam + ".png"))
    report = {"task": task, "instruction": facts["instruction"], "seed": seed, "step": obs["step"],
              "cameras": list(obs["images"]), "image_size": list(rgb.shape), "status": "ok"}
    (out / "libero.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
finally:
    sim.close()
