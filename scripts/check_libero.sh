#!/usr/bin/env bash
set -euo pipefail
source "$(dirname "$0")/../env.sh"
source "$RUA_HARNESS_LIBERO_ENV"
exec "$RUA_HARNESS_LIBERO_PYTHON" "$RUA_PROJECT/scripts/check_libero.py"
