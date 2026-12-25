"""Shared-file-system paths for the Phase 1 CPU simulator and private policy service."""

import os
import sys
from pathlib import Path


def harness_process():
    work = Path(os.environ["WORK_DIR"])
    runtime = work / "envs/9b-runtime"
    mesa = Path(os.environ.get("LIBERO_MESA_DIR", work / "envs/mesa"))
    os.environ.update(
        RUA_HARNESS_CPU_RENDER="1",
        LIBERO_MESA_DIR=str(mesa),
        CUDA_VISIBLE_DEVICES="",
        MUJOCO_GL="egl",
        PYOPENGL_PLATFORM="egl",
        EGL_PLATFORM="device",
        HEXA_EGL_DEVICE="",
        RUA_HARNESS_EGL_DEVICE="",
        __EGL_VENDOR_LIBRARY_FILENAMES=str(mesa / "share/glvnd/egl_vendor.d/50_mesa.json"),
        LIBGL_DRIVERS_PATH=str(mesa / "lib/dri"),
        GALLIUM_DRIVER="llvmpipe",
        LIBGL_ALWAYS_SOFTWARE="1",
        LP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1",
        RUA_HARNESS_LIBERO_PYTHON=str(runtime / "bench-libero/bin/python"),
        RUA_HARNESS_LIBERO_ENV=str(runtime / "libero-env.sh"),
    )
    exe = runtime / "harness/bin/python"
    if Path(sys.prefix) != exe.parent.parent:
        os.environ["LD_LIBRARY_PATH"] = str(mesa / "lib") + ":" + os.environ.get("LD_LIBRARY_PATH", "")
        os.execv(str(exe), [str(exe), *sys.argv])
    from fast_rua.envs.rua_harness.rendering import select_software_device

    select_software_device()
