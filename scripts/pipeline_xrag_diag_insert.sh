#!/bin/bash
# Insert the xRAG lr diagnosis (scripts/xrag_diag.py) between PISCO's NQ and TriviaQA runs: when the NQ summary
# appears, stop the chain (pipeline_chain_1030.sh -> pipeline_part2.sh -> TriviaQA, a few minutes in), run the
# diagnosis on GPU 1, then restart pipeline_part2.sh (it skips finished outputs, so it resumes at TriviaQA).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*"; }
while [ ! -f results/pisco_bergen/kilt_nq_n1000_k50.summary.json ]; do sleep 30; done
log "PISCO NQ done; stopping the chain"
kill 3831707 3968858 2>/dev/null
sleep 2
for p in $(ps -eo pid,args | awk '$3=="scripts/pisco_webqa5.py" {print $1}'); do kill $p; done
while ps -eo args | awk '$2=="scripts/pisco_webqa5.py"' | grep -q .; do sleep 5; done
sleep 10
log "xRAG diagnosis"
${PY_TRAIN:-python} scripts/xrag_diag.py 2>&1 | grep --line-buffered -v -i warn
log "restart Part 2"
bash scripts/pipeline_part2.sh > logs/pipeline_part2_resume1.log 2>&1
log "done"
