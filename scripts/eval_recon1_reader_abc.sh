#!/bin/bash
# Why does refining through the QA generator itself (my_own + recon loss) help QA less than refining through the
# original generator? (a) own reader rewrites the vectors refined with the original generator; (b) original
# generator rewrites the vectors refined through the own reader (transfer); (c) gentler own-reader refinement
# (lr 3e-3 K=10, lr 1e-2 K=3) -> QA. qca_test.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
T=data/processed/pisco_qca_test1000.jsonl
F=$M/qa_C_distill_recon1_from1400/final
log() { echo "[$(date '+%F %T')] $*"; }
log "(a) own reader rewrites vectors refined with the original generator"
$PY scripts/recon_eval.py --ckpt $F --data $T --name qca_test_qagen_refk10 --mem_dir $M/recon/step-1400/refined_k10/qca_test 2>&1 | grep "qagen_refk10 ("
log "(b) original generator rewrites vectors refined through the own reader"
$PY scripts/recon_eval.py --ckpt $F --data $T --name qca_test_origgen_refk10own --original_generator \
  --mem_dir $F/refined_k10_own/qca_test 2>&1 | grep "refk10own ("
log "(c) gentler own-reader refinement"
for t in "lr3e-3_k10 3e-3 10" "lr1e-2_k3 1e-2 3"; do
  set -- $t
  [ -f $F/refined_own_$1/qca_test/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $T --steps $3 --lr $2 \
    --batch_size 16 --shard_size 1008 --check 200 --out $F/refined_own_$1/qca_test 2>&1 | grep -E "check|Error"
  $PY scripts/qa_eval.py --ckpt $F --name qca_test_refown_$1 --data $T --mem_dir $F/refined_own_$1/qca_test 2>&1 | tail -1
done
log done
