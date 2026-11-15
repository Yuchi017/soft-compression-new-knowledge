#!/bin/bash
# Refinement through each model's own QA generator (decoder LoRA on, frozen) on qca_test, for my_own (setup C) and
# pisco_like (setup D); compare with refinement through the original generator (qca_test_refk10).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
T=data/processed/pisco_qca_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
for f in qa_C_distill_from1400 qa_D_distill_from1400; do
  C=$M/$f/final
  O=$C/refined_k10_qalora/qca_test
  log refine qca_test with the decoder LoRA on: $f
  [ -f $O/meta.json ] || $PY scripts/refine_dump.py --ckpt $C --data $T --steps 10 --batch_size 4 --shard_size 1000 \
    --check 200 --out $O 2>&1 | grep -E "check|Error"
  $PY scripts/qa_eval.py --ckpt $C --name qca_test_refk10_qalora --data $T --mem_dir $O --batch_size 8 2>&1 | tail -1
done
log done
