#!/bin/bash
# After the paper-todo queue: 4 vectors for the ICAE-like / PISCO-like designs (scripts/pipeline_mem4_bd.sh; the
# 4-vector reconstruction model and Recon-Comp already exist). Log: logs/wait_todo_then_mem4.log
cd "$(dirname "$0")/.."
while ! grep -q "todo experiments done" logs/wait_icae_then_todo.log 2>/dev/null; do sleep 60; done
bash scripts/pipeline_mem4_bd.sh >> logs/pipeline_mem4_bd.log 2>&1
echo "[$(date '+%F %T')] mem4 bd exited"
