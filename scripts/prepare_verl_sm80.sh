#!/usr/bin/env bash
# Prepare the shared A800 actor environment using the existing RUA Python and CUDA toolkit.
set -euo pipefail
source "$(dirname "$0")/../env.sh"
base="$VERL_ENV"
target="$WORK_DIR/envs/verl-sm80"
artifacts="$WORK_DIR/wheels/flash-attn-sm80"
archive="$artifacts/flash_attn-2.8.3.post1.tar.gz"
digest=55d5103ed846da8b56e0797acf4bde07dee4b1c7e8907fcfc6699c203030c348
dump="$WORK_DIR/tmp/cuda-binutils-13/usr/local/cuda-13.0/bin/cuobjdump"
source "$FAST_RUA_ROOT/scripts/gpu_process_variables.sh" "$base"
check_inputs() {
    echo "$digest  $archive" | sha256sum -c -
    test -x "$CUDA_HOME/bin/nvcc"
    test -x "$dump"
    "$base/bin/python" -c 'from importlib.metadata import version; import sys; assert sys.version_info[:2] == (3,12) and version("torch").startswith("2.13.0") and version("flash-attn")=="2.8.3.post1"; import pip, setuptools.build_meta' 
}
check_inputs
case "${1:-}" in
    --check) exit 0 ;;
    "") ;;
    *) echo "Usage: bash scripts/prepare_verl_sm80.sh [--check]" >&2; exit 2 ;;
esac
check_binary() {
    local so cubins
    [[ -x "$target/bin/python" ]] || return 1
    so=$("$target/bin/python" - <<'PY'
import importlib.util, sys, sysconfig
from pathlib import Path
site=Path(sysconfig.get_path("purelib"))
spec=importlib.util.find_spec("flash_attn_2_cuda")
if spec is None or Path(spec.origin).resolve().parent != site.resolve(): sys.exit(1)
print(spec.origin)
PY
) || return 1
    cubins=$("$dump" --list-elf "$so") || return 1
    grep -Eq 'sm_80([^[:alnum:]]|$)' <<< "$cubins"
}
if check_binary; then echo "SM80 FA2 already installed: $target"; exit 0; fi
exec 9>"$artifacts/build.lock"
flock 9
if check_binary; then echo "SM80 FA2 already installed: $target"; exit 0; fi
base_site=$("$base/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
if [[ ! -x "$target/bin/python" ]]; then
    "$base/bin/python" -m venv --without-pip "$target"
fi
site=$("$target/bin/python" -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
printf "import site; site.addsitedir('%s')\n" "$base_site" > "$site/rua-shared-verl.pth"
if [[ ! -e "$site/nvidia" ]]; then ln -s "$base_site/nvidia" "$site/nvidia"; fi
# Upstream derives CUDA_HOME from the active prefix. Its JIT compilers also need ninja on PATH.
if [[ ! -e "$target/bin/ninja" ]]; then ln -s "$base/bin/ninja" "$target/bin/ninja"; fi
"$target/bin/python" - "$base" "$target" <<'PY'
from pathlib import Path
import sys
base, target = map(Path, sys.argv[1:])
for name in ("ray","torchrun","vllm"):
    src=base/"bin"/name
    if src.is_file():
        data=src.read_bytes()
        prefix=b"#!"+str(base/"bin/python").encode()+b"\n"
        if data.startswith(prefix):
            dest=target/"bin"/name
            dest.write_bytes(b"#!"+str(target/"bin/python").encode()+b"\n"+data[len(prefix):])
            dest.chmod(0o755)
PY
scratch=$(mktemp -d /tmp/rua-sm80.XXXXXXXX)
trap 'rm -rf -- "$scratch"' EXIT
export TMPDIR="$scratch" TORCH_CUDA_ARCH_LIST=8.0 FLASH_ATTN_CUDA_ARCHS=80
export FLASH_ATTENTION_FORCE_BUILD=TRUE MAX_JOBS="${MAX_JOBS:-4}"
export CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++
wheel="$artifacts/flash_attn-2.8.3.post1-cp312-cp312-linux_x86_64.whl"
if [[ ! -s "$wheel" ]]; then
    "$base/bin/python" -m pip wheel --no-index --no-deps --no-build-isolation --no-cache-dir --wheel-dir "$scratch" "$archive"
    install -m 644 "$scratch/$(basename "$wheel")" "$wheel.partial"
    mv "$wheel.partial" "$wheel"
fi
"$target/bin/python" -m pip install --no-index --no-deps --ignore-installed "$wheel"
check_binary
echo "Verified SM80 FA2 in $target"
