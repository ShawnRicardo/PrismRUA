#!/bin/bash
set -eu
D=/srv/team
F=$D/code/1216/PrismRUA/Fast-RUA
R=$D/runs/1216/robolab9-step44
P=$D/packages/1216/robolab9/wheels
export WORK_DIR=$D/envs/1216/robolab9 OMNI_KIT_ACCEPT_EULA=YES
export PATH="$WORK_DIR/tools/usr/bin:$PATH"
exec 7>"$R/finish.lock"
flock -n 7 || exit 1
source "$F/scripts/install/common.sh"
s=$INSTALL_DIR/sim/robolab
export PATH="$WORK_DIR/bin:$PATH"
SIM_RUNTIME_DIR=$WORK_DIR/robolab_runtime
CHECKOUT=$SIM_RUNTIME_DIR/RoboLab
ROBOLAB_ENV=$WORK_DIR/envs/robolab
DEB_ARCH=amd64
UBUNTU_ARCHIVE_URL_NAME=UBUNTU_ARCHIVE_URL_amd64
cd "$CHECKOUT"
if [ -e "$SIM_RUNTIME_DIR/omni_config/omniverse.toml" ]; then exit; fi
if ps -p 981369 -o args=|grep -q 'uv sync --frozen --extra isaac51' && ! grep -q '^== 3' "$R/install2.log"; then
 kill -TERM 981369
 sleep 6
fi
if kill -0 977109 2>/dev/null; then echo "original installer active"; exit 1; fi
echo "Sync remaining dependencies"
env -u UV_NO_CONFIG UV_HTTP_TIMEOUT=900 UV_PROJECT_ENVIRONMENT="$ROBOLAB_ENV" uv sync --frozen --extra isaac51 --python "$ROBOLAB_PYTHON_VERSION" --no-install-package imageio-ffmpeg --no-install-package opencv-python --no-install-package opencv-python-headless --no-install-package llvmlite
echo "Waiting for verified wheels"
until (cd "$P" && sha256sum -c --quiet "$R/config/wheels.sha") 2>/dev/null; do sleep 60; done
uv pip install --python "$ROBOLAB_ENV/bin/python" --no-deps "$P"/*.whl
echo "Host libs"
until (cd "$SIM_RUNTIME_DIR/downloads/debs" && grep amd64 "$s/host_debs.sha256" |sha256sum --quiet -c -) 2>/dev/null; do sleep 60; done
source <(sed -n '/^install_host_libraries() {/,/^}/p' "$s/install.sh")
install_host_libraries
echo "Waiting for verified assets"
until test "$(tail -1 "$R/cache.log")" = 0; do sleep 90; done
until (cd "$SIM_RUNTIME_DIR/omni_content" && sha256sum --quiet -c "$s/remote_assets.sha256") 2>/dev/null; do sleep 60; done
source <(sed -n '/^echo "== 3b/,$p' "$s/install.sh")
echo "Ready"
