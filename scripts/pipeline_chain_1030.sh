#!/bin/bash
# Sequential re-run after the 10-30 morning overlap (pipeline_std.sh started without waiting, so std / cramming
# ran concurrently with other jobs on GPU 1 and parts died of OOM). Each step skips finished outputs.
# Order: finish pipeline_std.sh (pid 3771154) -> std again (fills OOM gaps) -> cramming -> Part 2.
cd "$(dirname "$0")/.."
while kill -0 3771154 2>/dev/null; do sleep 60; done
mv logs/pipeline_std.log logs/pipeline_std_run1.log
bash scripts/pipeline_std.sh > logs/pipeline_std.log 2>&1
bash scripts/pipeline_cramming.sh > logs/pipeline_cramming.log 2>&1
bash scripts/pipeline_part2.sh > logs/pipeline_part2.log 2>&1
