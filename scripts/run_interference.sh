#!/bin/bash
# 2026-11-12 (v2): interference test once the GPU is free (after the trade-off grid and the top-5 runs), since a
# paused job keeps its memory and the background worker then cannot load.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
while pgrep -f "^bash scripts/pipeline_top5_ours.sh(\.nqorg|\.swapcheck|\.freshtrunk|\.more|\.bergen5)?$" >/dev/null; do sleep 60; done   # 2026-11-12: before the Update set and the grid
${PY_TRAIN:-python} -u scripts/interference.py 2>&1 | grep --line-buffered -v -E "Warning|Fetching|Loading|warn"
