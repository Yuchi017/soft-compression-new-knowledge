#!/bin/bash
# "Train on the new data" baseline: continue our trained Qwen models (ICAE-like = qa_B, PISCO-like = qa_D) on
# labeled questions of the new kind, with distillation targets as in the original QA training:
#   new : 5,000 new-kind questions only;  mix : the same + 5,000 original training questions (replay, 1:1)
#   swap : counterfactual passages of our train split;  webqa : Web QA-style questions on FineFineWeb train documents
# 2 epochs (new 80 steps, mix 160 steps; batch 8 x 16), checkpoints every 40 steps. Eval: every checkpoint on the
# target set; final checkpoints on Wiki / Swap-Sub / Web QA / Fresh, and with K=10 refinement on the target set.
# Then the postponed jobs: PISCO entity rewrites (A/B) and the lr sweep. Log: logs/pipeline_newdata_train.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B
OLD=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000)
qa() {  # ckpt set [mem_dir suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
while kill -0 4144164 2>/dev/null; do sleep 60; done  # GPU: after scripts/run_pisco_fresh5.sh
log "uncertainty (tab:entropy)"
[ -f results/uncertainty/summary.json ] || $PYT scripts/uncertainty.py 2>&1 | grep -v -i warn | tail -5
for task in swap webqa; do
  [ $task = webqa ] && while kill -0 274862 2>/dev/null; do sleep 60; done  # after scripts/pipeline_newdata_gen.sh
  log "data $task"
  [ -f $N/${task}_mix.jsonl ] || $PYT scripts/build_newdata.py --task $task 2>&1 | grep -v Warning | tail -1
  [ -f $N/teacher_${task}_new.jsonl ] || $PYT scripts/qa_teacher.py --data $N/${task}_new.jsonl --out $N/teacher_${task}_new.jsonl 2>&1 | grep -v Warning | tail -1
  cat $N/teacher_${task}_new.jsonl $OLD > $N/teacher_${task}_all.jsonl
  for v in "B qa_B_distill_from1400" "D qa_D_distill_from1400"; do
    set -- $v; setup=$1; base=$M/$2/final
    for ver in new mix; do
      steps=80; [ $ver = mix ] && steps=160
      out=$M/newdata_${task}_${ver}_$setup
      log "train $out"
      [ -d $out/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup $setup --init $base \
        --train $N/${task}_$ver.jsonl --max_steps $steps --save_steps 40 --eval_steps 40 --answers $N/teacher_${task}_all.jsonl \
        --out $out > logs/newdata_${task}_${ver}_$setup.log 2>&1
      [ -d $out/final ] || { log "training $out failed"; continue; }
      for s in $(seq 40 40 $((steps-40))); do qa $out/step-$s $task; done
      qa $out/final $task
      ext=""; [ $setup = D ] && ext=--original_generator
      [ -f $out/final/refined_k10/${NAME[$task]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $out/final \
        --data ${TEST[$task]} --steps 10 --batch_size 16 --shard_size 1008 --check 0 $ext --out $out/final/refined_k10/${NAME[$task]} \
        2>&1 | grep -E "Error"
      qa $out/final $task _refk10
      for t in wiki swap webqa fresh; do [ $t = $task ] || qa $out/final $t; done
    done
  done
done
log "postponed: PISCO entity rewrites"; bash scripts/pipeline_pisco_entity.sh
log "postponed: lr sweep"; bash scripts/pipeline_lr_sweep.sh
log done
