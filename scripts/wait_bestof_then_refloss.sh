#!/bin/bash
# The first store_recon_loss call of pipeline_random_bestof.sh (Wiki, refined K=10 store) failed on 2026-11-03 because
# the output folder did not exist yet (fixed in store_recon_loss.py). Reruns that one call after the best-of control.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
C=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final
while ! grep -q "random best-of done" logs/pipeline_random_bestof.log 2>/dev/null; do sleep 120; done
${PY_TRAIN:-python} scripts/store_recon_loss.py --ckpt $C --data data/processed/pisco_qca_test1000.jsonl \
  --mem_dir $C/refined_k10/qca_test --out $C/random_bestof/loss_qca_test_refk10.json 2>&1 | grep -v -i -E "warn|Loading" | tail -1
echo "[$(date '+%F %T')] refk10 loss done"
