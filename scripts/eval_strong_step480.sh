#!/bin/bash
# Wiki-only vs mixed training over the same number of extra steps (replaces scripts/pipeline_branch700.sh): the last
# 475 steps of the long Wiki run (total step 1050 -> 1525) against 480 steps of mixed new-data training from the end
# of that run (strong_{swap,webqa}_mix*_D/step-480). Target set with and without K=10 refinement + Wiki.
# Run from scripts/pipeline_lr_sweep.sh. Log: logs/eval_strong_step480.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; M=ckpt/Qwen3.5-4B_Qwen3.5-4B
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl [webqa]=$D/webqa5v2_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000)
qa() {
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
for v in "strong_swap_mix20580_D swap" "strong_webqa_mixbig_D webqa"; do
  set -- $v; c=$M/$1/step-480; t=$2
  [ -d $c ] || { echo "missing $c"; continue; }
  qa $c $t
  [ -f $c/refined_k10/${NAME[$t]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $c --data ${TEST[$t]} --steps 10 \
    --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $c/refined_k10/${NAME[$t]} 2>&1 | grep -E "Error"
  qa $c $t _refk10; qa $c wiki
done
echo "[$(date '+%F %T')] done"
