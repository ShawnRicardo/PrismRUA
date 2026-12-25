"""Fetch released ModelScope artifacts into EFS. Resume ranges and verify published SHA-256."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import time
import subprocess
from urllib.parse import quote
from urllib.request import urlopen

BASE = "https://www.modelscope.cn"
ROOT = Path(os.environ["WORK_DIR"]) / "models"
CHUNK = 32 * 1024**2

def fetch_file(repo, item, folder):
    name, size, sha = item["Path"], item["Size"], item["Sha256"]
    if not sha:
        raise ValueError(f"missing digest for {name}")
    dest = folder / name
    dest.parent.mkdir(parents=True, exist_ok=True)
    stamp = dest.with_name(dest.name + ".sha256")
    if dest.is_file() and dest.stat().st_size == size and stamp.is_file() and stamp.read_text().strip() == sha:
        return
    url = f"{BASE}/models/{repo}/resolve/{item['Revision']}/{quote(name)}"
    partial = dest.with_name(dest.name + ".partial")
    diary = dest.with_name(dest.name + ".ranges." + sha)
    done = set(diary.read_text().splitlines()) if diary.exists() and partial.exists() and partial.stat().st_size == size else set()
    fd = os.open(partial, os.O_CREAT | os.O_RDWR, 0o600)
    os.ftruncate(fd, size)
    def transfer(start):
        end = min(size, start + CHUNK) - 1
        for attempt in range(5):
            try:
                result = subprocess.run(["curl", "--noproxy", "*", "-fLsS", "--connect-timeout", "15",
                    "--max-time", "150", "--range", f"{start}-{end}",
                    f"{url}?byte_offset={start}&attempt={attempt}"],
                    stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
                block = result.stdout
                if len(block) != end-start+1 or os.pwrite(fd, block, start) != len(block):
                    raise OSError("wrong response range or short write")
                return start
            except Exception as exc:
                print(f"retry {name} [{start},{end}] {type(exc).__name__}",flush=True)
                if attempt == 4:
                    raise
                time.sleep(2 ** attempt)
    try:
        with cf.ThreadPoolExecutor(max_workers=int(os.getenv("DOWNLOAD_WORKERS","10"))) as pool, diary.open("a", buffering=1) as log:
            jobs = [pool.submit(transfer, i) for i in range(0,size,CHUNK) if str(i) not in done]
            for future in cf.as_completed(jobs):
                log.write(f"{future.result()}\n")
    finally:
        os.close(fd)
    digest = hashlib.sha256()
    with partial.open("rb") as stream:
        while block := stream.read(8*1024**2):
            digest.update(block)
    if digest.hexdigest() != sha:
        diary.unlink(missing_ok=True)
        raise ValueError(f"hash mismatch for {name}")
    partial.replace(dest)
    stamp.write_text(sha+"\n")
    diary.unlink(missing_ok=True)
    print(f"verified {repo}/{name} {size:,}", flush=True)

def snapshot(repo):
    with urlopen(f"{BASE}/api/v1/models/{repo}/repo/files?Recursive=true", timeout=30) as response:
        files = json.load(response)["Data"]["Files"]
    folder = ROOT / repo.split("/")[-1]
    folder.mkdir(parents=True,exist_ok=True)
    selected = [entry for entry in files if entry["Type"] == "blob" and (repo != "facebook/sam3" or entry["Path"] == "sam3.pt")]
    if not selected:
        raise ValueError(f"no weights for {repo}")
    for item in sorted(selected, key=lambda entry:entry["Size"]):
        fetch_file(repo,item,folder)

if __name__ == "__main__":
    import sys
    snapshot(sys.argv[1])
