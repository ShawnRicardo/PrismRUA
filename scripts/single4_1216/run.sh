#!/bin/bash
source "$(dirname "$0")/config" "$1"
test -s "$1/validated"
test ! -e "$1/launch-settings.json"
test "$(cat "$PWD/runs/rl16-44-Tf8lkNOc/result")" = 0
exec python -B "$D/launch_9b.py" train
