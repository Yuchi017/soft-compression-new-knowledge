#!/bin/bash
# Refinement through the QA generator: the reconstruction loss is computed with the model's own (QA-trained, frozen)
# decoder LoRA ON, instead of the original generator. Still only the 8 vectors per passage are optimized.
# Decisions on val500 only; test sets are refined / evaluated only after that decision.
#   1. feasibility: can the QA generator rewrite the passage from the original vectors? (my_own, qca_test recon)
#   2. my_own: refine val500 with its decoder LoRA on -> QA on val500 (compare with val500_refk10 = .704)
#   3. pisco_like: same (compare with .776, refined with the original generator)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
V=data/processed/pisco_qca_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
log feasibility: my_own QA generator rewrites from the original vectors
$PY scripts/recon_eval.py --ckpt $M/qa_C_distill_from1400/final --data data/processed/pisco_qca_test1000.jsonl \
  --name qca_test_qalora 2>&1 | grep "qca_test_qalora ("
for f in qa_C_distill_from1400 qa_D_distill_from1400; do
  C=$M/$f/final
  O=$C/refined_k10_qalora/val
  log refine val500 with the decoder LoRA on: $f
  [ -f $O/meta.json ] || $PY scripts/refine_dump.py --ckpt $C --data data/processed/pisco_qca_val.jsonl --n 500 \
    --steps 10 --batch_size 16 --shard_size 256 --check 100 --out $O 2>&1 | grep -E "check|Error"
  $PY scripts/qa_eval.py --ckpt $C --name val500_refk10_qalora --data $V --mem_dir $O 2>&1 | tail -1
done
log done
