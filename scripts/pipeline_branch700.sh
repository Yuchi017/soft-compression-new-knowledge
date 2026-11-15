#!/bin/bash
# Branch experiment (question 2: does switching the last part of Wiki training to mixed new-data training raise
# Swap / Web QA faster than more Wiki?). From qa_D_wikimore/step-700 (134k Wiki questions), 350 steps of mixed
# training (new data 1:1 with old Wiki questions) for 475 steps, the same number of steps the Wiki-only run takes to its
# final checkpoint (both end with a fully decayed learning rate; ~1.5 / 1.8 epochs of the Swap / Web QA questions);
# step 352 is compared with Wiki-only step-1050 (Swap / Web QA scores from scripts/pipeline_strong_base.sh).
# Total-step numbering of the long Wiki run: this branch starts at 1050 and ends at 1525. Checkpoints at 16/80/160/240/352 and final:
# target with and without K=10 refinement (original generator) + Wiki. Note: a fresh learning-rate schedule, while
# the Wiki-only run continues its own decaying one.
# Also the main-text training curves and tab:newdata (decided 2026-11-03: branch only, no separate strong-base curves).
# Run from scripts/pipeline_lr_sweep.sh (first step). Log: logs/pipeline_branch700.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B; START=$M/qa_D_wikimore/step-700
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000)
qa() {
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
qaref() {
  qa $1 $2
  [ -f $1/refined_k10/${NAME[$2]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $1 --data ${TEST[$2]} --steps 10 \
    --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $1/refined_k10/${NAME[$2]} 2>&1 | grep -E "Error"
  qa $1 $2 _refk10
}
for v in "swap $N/swap_mix20580.jsonl $N/teacher_swap_all20580_clean.jsonl branch700_swap_D" \
         "webqa $N/webqa_mixbig.jsonl $N/teacher_webqa_allbig.jsonl branch700_webqa_D"; do
  set -- $v; t=$1; out=$M/$4
  log "train $out (475 steps from $START)"
  [ -d $out/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup D --init $START --train $2 \
    --max_steps 475 --save_steps 16 --eval_steps 16 --answers $3 --out $out > logs/$4.log 2>&1
  [ -d $out/final ] || { log "training $out failed"; continue; }
  for c in step-16 step-80 step-160 step-240 step-352 final; do [ -d $out/$c ] && { qaref $out/$c $t; qa $out/$c wiki; }; done
  for c in step-80 final; do [ -d $out/$c ] && qa $out/$c fresh; done  # transfer (tab:newdata)
done
log "branch done"
