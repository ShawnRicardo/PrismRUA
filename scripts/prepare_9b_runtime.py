"""Create EFS-only 9B harness, LIBERO and SAM3 environments from the existing locked installation."""
import json
import os
from importlib import metadata
from pathlib import Path
import subprocess
import sys
import tempfile

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

work = Path(os.environ["WORK_DIR"]).resolve()
base = work/"envs/9b-runtime"
base.mkdir(exist_ok=True)
standalone = work/"envs/uv-python/cpython-3.11.16-linux-x86_64-gnu/bin/python3.11"
if not standalone.is_file():
    raise SystemExit("Install CPython 3.11.16 using uv python install into $WORK_DIR/envs/uv-python")
if Path(sys.prefix).resolve() != (work/"envs/sam3").resolve():
    raise SystemExit("Run preparation with the original $SAM3_PYTHON so dependency versions match")
for name in ("harness", "bench-libero", "sam3"):
    dest = base/name
    if not (dest/"pyvenv.cfg").exists():
        subprocess.run([standalone,"-m","venv","--without-pip",dest],check=True)
    site = dest/"lib/python3.11/site-packages"
    old_site = work/"envs"/name/"lib/python3.11/site-packages"
    (site/"rua-efs-shared.pth").write_text(f"import site; site.addsitedir({str(old_site)!r})\n")
libero_profile = (work/"datasets/libero-pro/env.sh").read_text()
(base/"libero-env.sh").write_text(libero_profile.replace(str(work/"envs/bench-libero"),str(base/"bench-libero")))

# SAM3 previously inherited CUDA Torch and several optional image dependencies from a shared Conda prefix.
# Copy their distribution-recorded runtime files, preserving the pinned versions and relative library names.
source = (Path(sys.base_prefix)/"lib/python3.11/site-packages").resolve()
target = base/"sam3/lib/python3.11/site-packages"
todo = ["sam3","torch","torchvision","pillow","einops","decord","pycocotools","opencv-python","psutil","setuptools"]
versions = {}
files = set()
while todo:
    name = canonicalize_name(todo.pop())
    if name in versions:
        continue
    dist = metadata.distribution(name)
    versions[name] = dist.version
    location = Path(dist.locate_file("")).resolve()
    if location == source:
        if not dist.files:
            raise ValueError(f"{name} has no RECORD")
        for part in dist.files:
            if ".." not in part.parts and "__pycache__" not in part.parts and not part.is_absolute():
                if (source/part).is_file():
                    files.add(str(part))
    elif not location.is_relative_to(work):
        raise ValueError(f"unexpected package root: {name} {location}")
    for spec in dist.requires or ():
        req = Requirement(spec)
        if req.marker is None or req.marker.evaluate({"extra":""}):
            todo.append(req.name)
with tempfile.NamedTemporaryFile(dir=base,mode="w") as listing:
    listing.write("\n".join(sorted(files))+"\n")
    listing.flush()
    print(f"Copying {len(files)} files across {len(versions)} SAM3 runtime distributions",flush=True)
    subprocess.run(["rsync","-aL","--files-from",listing.name,str(source)+"/",str(target)+"/"],check=True)
(base/"sam3-packages.json").write_text(json.dumps(versions,sort_keys=True,indent=2)+"\n")
print(base)
