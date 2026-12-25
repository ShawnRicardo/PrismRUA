#!/bin/bash
source "$(dirname "$0")/config" "$1"
export CUDA_VISIBLE_DEVICES=""
for j in {1..1440}; do
 test ! -f "$MODEL/model.safetensors" || break
 sleep 30
done
test "$(stat -c%s "$MODEL/model.safetensors")" = 10350019328
python -B -c 'from safetensors import safe_open; import os; f=safe_open(os.environ["MODEL"]+"/model.safetensors",framework="pt",device="cpu");print(len(f.keys()),"tensors");assert len(f.keys())>100'
python -B "$D/launch_9b.py" train --compose
echo validated >"$1/validated"
