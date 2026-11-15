#!/bin/bash
# 2026-11-12: full trade-off grid instead of choosing lr: lr {1e-2, 3e-2} x K {5, 10, 30, 50} for the PISCO-like Qwen
# models with 4 / 8 / 24 vectors (original generator), Swap-Sub / Web QA / Wiki; existing runs are reused.
# Cheap K first. Log: logs/pipeline_tradeoff_grid.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
# (previous runner already finished)
declare -A DATA=([swap2_sub]=$D/qca_swap_v2_test1000.jsonl [webqa2n1000]=$D/webqa5v2_test1000.jsonl [qca_test]=$D/pisco_qca_test1000.jsonl)
for K in 5 10 30 50; do for lr in 1e-2 3e-2; do
  for m in qa_D_distill_mem4_from1400 qa_D_distill_from1400 qa_D_distill_mem24_from1400; do
    Q=$M/$m/final
    for s in swap2_sub webqa2n1000 qca_test; do
      if [ $K = 10 ] && [ $lr = 1e-2 ]; then continue; fi          # main recipe: refined_k10, *_refk10
      name=${s}_refk${K}_lr$lr; mem=$Q/refined_k${K}_lr$lr/$s
      [ -f $Q/qa_eval/$name.summary.json ] && continue
      log "$m K=$K lr=$lr $s"
      [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data ${DATA[$s]} --steps $K --lr $lr --batch_size 16 \
          --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep --line-buffered -E "Error|Traceback"
      $PY scripts/qa_eval.py --ckpt $Q --name $name --data ${DATA[$s]} --mem_dir $mem 2>&1 | grep -v Warning | tail -1
    done
  done
done; done
log "grid done"
