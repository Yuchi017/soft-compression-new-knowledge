#!/bin/bash
# 2026-11-12: strictly serial GPU use: wait for the top-5 runner, then the trade-off grid (resumes; finished runs are
# skipped), then the interference test.
cd "$(dirname "$0")/.."
while pgrep -f "^bash scripts/pipeline_top5_ours.sh" >/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] grid restart"; bash scripts/pipeline_tradeoff_grid.sh >> logs/pipeline_tradeoff_grid.log 2>&1
echo "[$(date '+%F %T')] interference"; bash scripts/run_interference.sh > logs/interference.log 2>&1
echo "[$(date '+%F %T')] all done"
