#!/bin/bash
# 2026-11-12: the trade-off grid's scheduler died when it was paused (SIGSTOP) by pipeline_top5_ours.sh; restart it
# after the top-5 runs (finished grid runs are skipped). Log: logs/pipeline_tradeoff_grid.log (appended)
cd "$(dirname "$0")/.."
while pgrep -f "^bash scripts/(pipeline_top5_ours.sh|run_interference.sh)" >/dev/null; do sleep 60; done   # 2026-11-12: after the interference test
echo "[$(date '+%F %T')] grid restarted after the top-5 runs" >> logs/pipeline_tradeoff_grid.log
exec bash scripts/pipeline_tradeoff_grid.sh >> logs/pipeline_tradeoff_grid.log 2>&1
