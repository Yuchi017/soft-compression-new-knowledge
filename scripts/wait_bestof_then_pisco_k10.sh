#!/bin/bash
# After the best-of-random control: pause the queue, rerun the one missed recon-loss call, run pipeline_pisco_k10.sh,
# then restart pipeline_lr_sweep.sh (finished steps skipped). Log: logs/wait_bestof_then_pisco_k10.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
log() { echo "[$(date '+%F %T')] $*"; }
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 60; done
sleep 10
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do kill $p 2>/dev/null; done
sleep 10
C=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final
${PY_TRAIN:-python} scripts/store_recon_loss.py --ckpt $C --data data/processed/pisco_qca_test1000.jsonl \
  --mem_dir $C/refined_k10/qca_test --out $C/random_bestof/loss_qca_test_refk10.json 2>&1 | grep -v -i -E "warn|Loading" | tail -1
log "refk10 loss done"
bash scripts/pipeline_pisco_k10.sh >> logs/pipeline_pisco_k10.log 2>&1
log "restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
