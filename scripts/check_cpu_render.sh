#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$RUA_HARNESS_LIBERO_ENV"
export RUA_SMOKE_DIR="$WORK_DIR/runs/smoke/cpu" XDG_RUNTIME_DIR="$WORK_DIR/runs/smoke/cpu/xdg"
mkdir -p -m 700 "$XDG_RUNTIME_DIR"
export RUA_HARNESS_CPU_RENDER=1 RUA_HARNESS_EGL_DEVICE= HEXA_EGL_DEVICE= EGL_PLATFORM=device CUDA_VISIBLE_DEVICES=
export __EGL_VENDOR_LIBRARY_FILENAMES="$LIBERO_MESA_DIR/share/glvnd/egl_vendor.d/50_mesa.json"
export LIBGL_DRIVERS_PATH="$LIBERO_MESA_DIR/lib/dri" GALLIUM_DRIVER=llvmpipe LIBGL_ALWAYS_SOFTWARE=1 LP_NUM_THREADS=1
export LD_LIBRARY_PATH="$LIBERO_MESA_DIR/lib:$RUA_HARNESS_HOST_LIB:$LD_LIBRARY_PATH"
exec "$RUA_HARNESS_LIBERO_PYTHON" "$RUA_PROJECT/scripts/check_libero.py"
