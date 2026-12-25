"""Record CUDA targets of the actual installed extension files, including PTX-only fallbacks."""
import json
import os
import re
import subprocess
from importlib import metadata
from pathlib import Path

work = Path(os.environ["WORK_DIR"])
out = work/"runs/grpo_9b_a800"
out.mkdir(parents=True,exist_ok=True)
binary = os.environ.get("CUOBJDUMP","cuobjdump")
def command(*args):
    proc = subprocess.run(args,text=True,capture_output=True)
    return {"exit":proc.returncode,"stdout":proc.stdout.strip(),"stderr":proc.stderr.strip()}
records = {}
for distribution, names in [("flash-attn",["flash_attn_2_cuda"]),("lmcache",["cuda_ops","lmcache_fs","lmcache_native","lmcache_redis"]),("vllm",["_vllm_fa2_C"])]:
    dist = metadata.distribution(distribution)
    for name in names:
        candidates = [Path(dist.locate_file(p)).resolve() for p in dist.files or [] if p.name.startswith(name+".") and p.suffix == ".so"]
        if len(candidates) != 1:
            raise ValueError(f"{name}: unexpected installation {candidates}")
        path = candidates[0]
        elf, ptx = command(binary,"--list-elf",str(path)),command(binary,"--list-ptx",str(path))
        sections=command("readelf","-SW",str(path))
        has_fatbin = any(x in sections["stdout"] for x in (".nv_fatbin",".nvFatBinSegment",".nv_relfatbin"))
        explicit_host_only = not has_fatbin and all("does not contain device code" in info["stderr"] for info in (elf,ptx))
        if sections["exit"] or ((elf["exit"] or ptx["exit"]) and not explicit_host_only):
            raise RuntimeError(str((sections["exit"],elf,ptx)))
        sass = sorted(set(re.findall(r"\bsm_(\d+[af]?)\b",elf["stdout"])))
        ptx_arch = sorted(set(re.findall(r"\bsm_(\d+[af]?)\b",ptx["stdout"])))
        if has_fatbin and not (sass or ptx_arch):
            raise ValueError(f"could not decode fatbin of {path}: {elf} {ptx}")
        records[name] = {"distribution":distribution,"version":dist.version,"path":str(path),"size_bytes":path.stat().st_size,
                         "sass":sass,"ptx":ptx_arch,"has_fatbin":has_fatbin,"elf_list":elf,"ptx_list":ptx}
result = {"cuobjdump":command(binary,"--version")["stdout"],"extensions":records}
(out/"cuda-targets.json").write_text(json.dumps(result,indent=2)+"\n")
print(json.dumps({k:{f:v[f] for f in ("version","sass","ptx","has_fatbin")} for k,v in records.items()}))
