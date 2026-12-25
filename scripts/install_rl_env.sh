#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
build="$WORK_DIR/src/rl-build"
mkdir -p "$build" "$WORK_DIR/cache/uv"
touch "$WORK_DIR/cache/uv/.lock"
# The release bundles the patched verl sources without the nested Git metadata checked by its installer.
rsync -a --exclude=.git --exclude=logs --exclude=/3rdparty/verl/src/ "$FAST_RUA_ROOT/" "$build/"
if [[ ! -e "$build/3rdparty/verl/src" ]]; then
  ln -s "$FAST_RUA_ROOT/3rdparty/verl/src" "$build/3rdparty/verl/src"
fi
export UV_DEFAULT_INDEX=https://mirrors.aliyun.com/pypi/simple UV_LINK_MODE=copy MAX_JOBS="${RUA_BUILD_JOBS:-8}" CUDA_ARCH=8.9
export no_proxy="${no_proxy:-},.aliyun.com,.nvidia.com" NO_PROXY="${NO_PROXY:-},.aliyun.com,.nvidia.com"
# EFS cannot atomically move directories or create hard links. uv uses RAM to unpack packages.
if [[ -n "${RUA_UV_SEED_DIR:-}" ]]; then
  scratch="$RUA_UV_SEED_DIR"
  [[ "$scratch" == /dev/shm/rua-rl-uv.* && -d "$scratch" && -O "$scratch" ]]
else
  scratch=$(mktemp -d /dev/shm/rua-rl-uv.XXXXXXXX)
fi
trap 'rm -rf -- "$scratch"' EXIT
export RUA_UV_STAGING="$scratch"
cubin="$WORK_DIR/wheels/flashinfer/flashinfer_cubin-0.6.16.post3-py3-none-any.whl"
if [[ -f "$cubin" ]]; then
  export FLASHINFER_CUBIN_WHEELS="$WORK_DIR/wheels/flashinfer"
fi
python3 - "$build/scripts/install/common.sh" <<'PYENV'
import sys
from pathlib import Path
p=Path(sys.argv[1])
s=p.read_text().replace('export UV_CACHE_DIR=$WORK_DIR/cache/uv','export UV_CACHE_DIR=$RUA_UV_STAGING')
s=s.replace('unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV','unset CONDA_PREFIX CONDA_DEFAULT_ENV VIRTUAL_ENV\nexport LD_LIBRARY_PATH=$WORK_DIR/compat/usr/local/cuda-13.0/compat\nexport CC=/usr/bin/gcc CXX=/usr/bin/g++ CUDAHOSTCXX=/usr/bin/g++')
p.write_text(s)
PYENV
# Pass checksum-verified wheel files directly to the original resolver.
python3 - "$build/scripts/install/verl/install.sh" <<'PYCACHE'
from pathlib import Path
import sys
p = Path(sys.argv[1])
s = p.read_text()
before = '  create_environment "$VERL_ENV" "$VERL_PYTHON_VERSION"'
after = '''  local pinned_wheels=()
  if compgen -G "$WORK_DIR/wheels/pinned/*.whl" >/dev/null; then
    pinned_wheels=("$WORK_DIR"/wheels/pinned/*.whl)
  fi
  create_environment "$VERL_ENV" "$VERL_PYTHON_VERSION"'''
s = s.replace(before, after)
s = s.replace('-r "$VERL_SRC/requirements.txt"', '-r "$VERL_SRC/requirements.txt" "${pinned_wheels[@]}"')
s = s.replace('-e "$VERL_SRC" -e "$ROOT"', '-e "$FAST_RUA_ROOT/3rdparty/verl/src" -e "$FAST_RUA_ROOT"')
p.write_text(s)
PYCACHE
bash "$build/scripts/install.sh" verl
