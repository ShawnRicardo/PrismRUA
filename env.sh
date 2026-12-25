export RUA_PROJECT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export WORK_DIR="$RUA_PROJECT"
export FAST_RUA_ROOT="$RUA_PROJECT/Fast-RUA"
export HF_HOME="$WORK_DIR/cache/huggingface" HF_HUB_CACHE="$WORK_DIR/cache/huggingface/hub" HF_XET_CACHE="$WORK_DIR/cache/huggingface/xet"
export XDG_CACHE_HOME="$WORK_DIR/cache" PIP_CACHE_DIR="$WORK_DIR/cache/pip" UV_CACHE_DIR="$WORK_DIR/cache/uv" UV_PYTHON_INSTALL_DIR="$WORK_DIR/envs/python"
export MODELSCOPE_CACHE="$WORK_DIR/cache/modelscope" TORCH_HOME="$WORK_DIR/cache/torch" TMPDIR="$WORK_DIR/tmp" CONDA_PKGS_DIRS="$WORK_DIR/cache/conda" HF_DATASETS_CACHE="$WORK_DIR/cache/datasets"
export TRITON_CACHE_DIR="$WORK_DIR/cache/triton" CUDA_CACHE_PATH="$WORK_DIR/cache/cuda" TORCH_EXTENSIONS_DIR="$WORK_DIR/cache/torch_extensions" MPLCONFIGDIR="$WORK_DIR/cache/matplotlib"
export RAY_TMPDIR="$WORK_DIR/tmp" RAY_DEDUP_LOGS=1 RUN_ROOT="$WORK_DIR/runs"
export RUA_HARNESS_ROOT="$FAST_RUA_ROOT/harness" RUA_HARNESS_PYTHON="$WORK_DIR/envs/harness/bin/python" RUA_HARNESS_LIBERO_PYTHON="$WORK_DIR/envs/bench-libero/bin/python" RUA_HARNESS_LIBERO_ENV="$WORK_DIR/datasets/libero-pro/env.sh"
export SAM3_CHECKPOINT_PATH="$WORK_DIR/models/sam3/sam3.pt" SAM3_PYTHON="$WORK_DIR/envs/sam3/bin/python"
export MODEL="$WORK_DIR/models/Fast-RUA-9B-SFT" VERL_ENV="$WORK_DIR/envs/verl"
export PYTHONPATH="$FAST_RUA_ROOT/src:$RUA_HARNESS_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export RUA_INFERENCE_PYTHON="$WORK_DIR/envs/inference/bin/python"
export LOCAL_DIR="$WORK_DIR/cache/nodes/$(hostname -s)"
export RUA_HARNESS_HOST_LIB="$WORK_DIR/envs/egl/lib"
export LD_LIBRARY_PATH="$WORK_DIR/compat/usr/local/cuda-13.0/compat:$RUA_HARNESS_HOST_LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export UV_LINK_MODE=copy
export RUA_HARNESS_BENCH=libero
export HF_HUB_DISABLE_TELEMETRY=1
export LIBERO_MESA_DIR="$WORK_DIR/envs/mesa"
export RUA_HARNESS_SAM3_URL="${RUA_HARNESS_SAM3_URL:-http://127.0.0.1:18300}"
