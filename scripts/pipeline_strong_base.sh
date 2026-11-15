#!/bin/bash
# Strong base for the main training experiments (decided 2026-11-03): the PISCO-like model trained on all 195k Wiki
# questions (qa_D_wikimore/final) instead of the 45k one (qa_D_distill_from1400/final).
# 1. Every checkpoint of the long Wiki run on Swap-Sub and Web QA, with and without K=10 refinement (does more
#    familiar training help on new data?); the final checkpoint also on Fresh and NQ-Swap (main table).
# 2. From qa_D_wikimore/final: Swap (20,580) and Web QA (16,564) training curves, mixed 1:1 with old Wiki questions,
#    2 epochs, checkpoints at ~1k/5k/10k/15k/end of epoch 1/final: target with and without refinement + Wiki;
#    the ~5k and final checkpoints also on Fresh (transfer, tab:newdata).
# 3. Restart the remaining queue (scripts/pipeline_lr_sweep.sh: ICAE-like appendix runs, lr sweep).
# Log: logs/pipeline_strong_base.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B; BASE=$M/qa_D_wikimore/final
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl [nqswap]=$D/std_nqswap_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000 [nqswap]=std_nqswap)
qa() {  # ckpt set [suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
qaref() {  # ckpt set: with and without refinement (original generator)
  qa $1 $2
  [ -f $1/refined_k10/${NAME[$2]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $1 --data ${TEST[$2]} --steps 10 \
    --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $1/refined_k10/${NAME[$2]} 2>&1 | grep -E "Error"
  qa $1 $2 _refk10
}

log "1. Wiki checkpoints on new data"
for c in $M/qa_D_wikimore/final $M/qa_D_wikimore/step-1050 $M/qa_D_wikimore/step-700 $M/qa_D_wikimore/step-350 \
         $M/qa_D_distill_from1400/step-210 $M/qa_D_distill_from1400/step-70; do
  for t in swap webqa; do qaref $c $t; done
done
for t in fresh nqswap; do qaref $BASE $t; done

train_curve() {  # name train teacher steps evals
  local out=$M/$1 ev
  log "2. train $out ($4 steps)"
  [ -d $out/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup D --init $BASE --train $2 \
    --max_steps $4 --save_steps 16 --eval_steps 16 --answers $3 --out $out > logs/$1.log 2>&1
  [ -d $out/final ] || { log "training $out failed"; return; }
  for ev in $5 final; do
    c=$out/step-$ev; [ $ev = final ] && c=$out/final
    [ -d $c ] || continue
    qaref $c $6; qa $c wiki
    [ $ev = 80 ] || [ $ev = final ] && qa $c fresh
  done
}
train_curve strong_swap_mix20580_D $N/swap_mix20580.jsonl $N/teacher_swap_all20580_clean.jsonl 644 "16 80 160 240 320" swap
train_curve strong_webqa_mixbig_D $N/webqa_mixbig.jsonl $N/teacher_webqa_allbig.jsonl 528 "16 80 160 240 272" webqa
log "strong base done; restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
