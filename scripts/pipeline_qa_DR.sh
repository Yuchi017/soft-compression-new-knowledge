#!/bin/bash
# D_R vs D_cont: continue qa_D_distill's decoder for 140 steps (17,920 rows = the first rows of D's own training
# shuffle, distillation targets) with D's compressor frozen (setup C semantics, --init = D final).
#   D_R    reads D's refined vectors (original generator's reconstruction loss, K=10)
#   D_cont reads D's original vectors (control for the extra training steps)
# Runs before setup B (scripts/pipeline_qa_B.sh waits for this script); refinement batch 16 as for the test sets.
# Sanity check: D_cont step-0 val match must equal D's final (0.875).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
F=$M/qa_D_distill_from1400/final
R=$F/refined_k10
log() { echo "[$(date '+%F %T')] $*"; }
log refine D vectors: train 17920 + val 500
[ -f $R/val/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $D/pisco_qca_val.jsonl --n 500 --steps 10 \
    --original_generator --out $R/val 2>&1 | grep "check on"
[ -f $R/train/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $D/pisco_qca_train.jsonl --n 17920 --steps 10 \
    --original_generator --out $R/train 2>&1 | grep "check on"
[ -f $R/train/meta.json ] || { log "refinement failed, abort"; exit 1; }
for t in "qa_DR_distill $R" "qa_Dcont_distill"; do
  set -- $t
  log train $M/$1
  [ -d $M/$1/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $F --n_train 17920 \
      --max_steps 140 --eval_steps 70 --save_steps 70 --answers $A ${2:+--mem_dir $2} --out $M/$1 \
      > logs/Qwen3.5-4B_Qwen3.5-4B_$1.log 2>&1
  [ -d $M/$1/final ] || { log "training $1 failed, abort"; exit 1; }
  grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_$1.log
done
qa() {  # ckpt name data [mem_dir] [field]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 ${4:+--mem_dir $4} ${5:+--field $5} 2>&1 | grep -v Warning | tail -1
}
log eval
for c in qa_DR_distill qa_Dcont_distill; do
  G=$M/$c/final
  qa $G qca_test_refk10 $D/pisco_qca_test1000.jsonl $R/qca_test
  qa $G swap_sub_refk10 $D/qca_swap_test1000.jsonl $R/swap_sub
  qa $G swap_org_refk10 $D/qca_swap_test1000.jsonl $R/swap_org org_context
done
G=$M/qa_Dcont_distill/final
qa $G qca_test $D/pisco_qca_test1000.jsonl
qa $G swap_sub $D/qca_swap_test1000.jsonl
qa $G swap_org $D/qca_swap_test1000.jsonl "" org_context
log done
