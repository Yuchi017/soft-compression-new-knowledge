#!/bin/bash
# Paper-todo experiments after the ICAE runs: (1) lr / K sweep of our models (tail of scripts/pipeline_lr_sweep.sh;
# finished steps skipped), (2) 24 vectors for ICAE-like / PISCO-like (scripts/pipeline_mem24_bd.sh), (3) the
# start x generator grid on Llama (scripts/pipeline_startgen_llama.sh). Log: logs/wait_icae_then_todo.log
cd "$(dirname "$0")/.."
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "icae full done" logs/pipeline_icae_full.log 2>/dev/null; do sleep 60; done
sleep 10
log "lr sweep"; bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
log "mem24 B/D"; bash scripts/pipeline_mem24_bd.sh >> logs/pipeline_mem24_bd.log 2>&1
log "startgen llama"; bash scripts/pipeline_startgen_llama.sh >> logs/pipeline_startgen_llama.log 2>&1
log "todo experiments done"
