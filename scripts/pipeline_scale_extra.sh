#!/bin/bash
# Data-scaling points added after scripts/pipeline_newdata_scale.sh. Each row: setup, target task, train file, steps
# (2 epochs at 128 rows/step), save interval, distillation targets, output name, [checkpoints to evaluate too].
# The 20,580 runs give the 1k/5k/10k/15k/20k points as checkpoints of one run (new questions seen once by then). mix = new n + old Wiki n (1:1, the
# same old rows as the 5k mix sets; data/newdata/*_mix{n}.jsonl).
#   1. PISCO-like (qa_D) mix: Swap 1k / 20,580, Web QA 1k        -> main-text scaling figure
#   2. ICAE-like (qa_B) new : Web QA 1k, Swap 20,580 rerun       -> appendix (the first 20,580 run hit 2 teacher
#      answers containing "</think>"; cleaned copy teacher_swap_all20580_clean.jsonl; failed run kept as *_aborted1)
#   3. ICAE-like (qa_B) mix : Swap 1k / 20,580, Web QA 1k        -> appendix
# PISCO-like new-only points: scripts/pipeline_scale_extra2.sh (after the lr sweep).
# Usage: bash scripts/pipeline_scale_extra.sh scripts/scale_rows/<rows>.txt (called from scripts/pipeline_lr_sweep.sh).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B
declare -A BASE=([B]=$M/qa_B_distill_from1400/final [D]=$M/qa_D_distill_from1400/final)
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000)
qa() {  # ckpt set [suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
TS=$N/teacher_swap_all.jsonl; TS20=$N/teacher_swap_all20580_clean.jsonl; TW=$N/teacher_webqa_all.jsonl
ROWS=(
  "D swap  $N/swap_mix1000.jsonl   32  16  $TS   newdata_swap_mix1000_D"
  "D swap  $N/swap_mix20580.jsonl  644 160 $TS20 newdata_swap_mix20580_D"
  "D webqa $N/webqa_mix1000.jsonl  32  16  $TW   newdata_webqa_mix1000_D"
  "B webqa $N/webqa_new1000.jsonl  16  8   $TW   newdata_webqa_new1000_B"
  "B swap  $N/swap_new20580.jsonl  322 80  $TS20 newdata_swap_new20580_B"
  "B swap  $N/swap_mix1000.jsonl   32  16  $TS   newdata_swap_mix1000_B"
  "B swap  $N/swap_mix20580.jsonl  644 160 $TS20 newdata_swap_mix20580_B"
  "B webqa $N/webqa_mix1000.jsonl  32  16  $TW   newdata_webqa_mix1000_B"
)
[ -n "$1" ] && mapfile -t ROWS < "$1"
for v in "${ROWS[@]}"; do
  set -- $v; setup=$1; task=$2; train=$3; steps=$4; save=$5; teach=$6; out=$M/$7; evals=${8:-}
  log "train $out"
  [ -d $out/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup $setup --init ${BASE[$setup]} \
    --train $train --max_steps $steps --save_steps $save --eval_steps $save --answers $teach --out $out > logs/$7.log 2>&1
  [ -d $out/final ] || { log "training $out failed"; continue; }
  ext=""; [ $setup = D ] && ext=--original_generator
  for c in ${evals//,/ } final; do  # optional 8th column: intermediate checkpoints (step numbers) to evaluate too
    [ $c = final ] || c=step-$c
    qa $out/$c $task
    [ -f $out/$c/refined_k10/${NAME[$task]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $out/$c --data ${TEST[$task]} \
      --steps 10 --batch_size 16 --shard_size 1008 --check 0 $ext --out $out/$c/refined_k10/${NAME[$task]} 2>&1 | grep -E "Error"
    qa $out/$c $task _refk10
    [ $task = wiki ] || qa $out/$c wiki  # target + Wiki only; other sets later from the saved checkpoints
  done
done
log "scale extra done"
