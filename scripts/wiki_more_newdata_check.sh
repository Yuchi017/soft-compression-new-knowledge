#!/bin/bash
# Does more Wiki QA training help on new data? qa_D_wikimore/step-1050 (179k Wiki questions, best Wiki .814) on
# Swap-Sub and Web QA, with and without K=10 refinement (original generator); compare with qa_D_distill_from1400/final
# (45k). Waits until the ICAE-like Swap 20k run has finished training (its evaluations need little memory), so it
# never shares GPU 1 with a training job. Log: logs/wiki_more_newdata_check.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; C=$M/qa_D_wikimore/step-1050; D=data/processed
# (started by scripts/wiki_more_newdata_check2.sh when GPU 1 is free)
for t in "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
  set -- $t; n=$1; W=$2
  [ -f $C/qa_eval/$n.summary.json ] || { echo -n "$C "; $PYT scripts/qa_eval.py --ckpt $C --name $n --data $W 2>&1 | grep -v Warning | tail -1; }
  [ -f $C/refined_k10/$n/meta.json ] || $PYT scripts/refine_dump.py --ckpt $C --data $W --steps 10 --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $C/refined_k10/$n 2>&1 | grep -E "Error"
  [ -f $C/qa_eval/${n}_refk10.summary.json ] || { echo -n "$C "; $PYT scripts/qa_eval.py --ckpt $C --name ${n}_refk10 --data $W --mem_dir $C/refined_k10/$n 2>&1 | grep -v Warning | tail -1; }
done
echo "[$(date '+%F %T')] done"
