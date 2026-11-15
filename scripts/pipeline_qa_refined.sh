#!/bin/bash
# after refining the 44,800 training passages (refine_dump pid 1509036):
#   1. train qa_R = setup C on refined vectors (same recipe as qa_C)   2. refine the three test sets (same K=10)
#   3. QA probe: qa_R on refined vectors, qa_C on refined vectors (qa_C on original vectors already exists)
cd "$(dirname "$0")/.." || exit 1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
O=$M/recon/step-1400/refined_k10
QR=$M/qa_C_refk10_from1400
export CUDA_VISIBLE_DEVICES=1
while kill -0 1509036 2>/dev/null; do sleep 60; done
[ -f $O/train/meta.json ] || { echo "train refinement did not finish, abort"; exit 1; }
echo "[$(date '+%F %T')] train refinement done: $(grep -o '"check_exact": [0-9.]*' $O/train/meta.json)"

refine() {  # name data [field]
  [ -f $O/$1/meta.json ] && { echo "skip refine $1"; return; }
  echo "[$(date '+%F %T')] refine $1"
  $PY scripts/refine_dump.py --ckpt $M/recon/step-1400 --data $2 --field ${3:-context} --steps 10 --shard_size 1008 \
    --check 200 --out $O/$1 2>&1 | grep "check on"
}
if [ ! -d $QR/final ]; then
  echo "[$(date '+%F %T')] train qa_R"
  PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $M/recon/step-1400 --n_train 44800 --max_steps 350 \
    --eval_steps 70 --save_steps 70 --mem_dir $O --out $QR > logs/Qwen3.5-4B_Qwen3.5-4B_qa_C_refk10_from1400.log 2>&1
  [ -d $QR/final ] || { echo "qa_R training failed, abort"; exit 1; }
fi

refine qca_test data/processed/pisco_qca_test1000.jsonl
refine swap_sub data/processed/qca_swap_test1000.jsonl
refine swap_org data/processed/qca_swap_test1000.jsonl org_context

qa() {  # ckpt name data mem_subdir [field]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $1 $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 --mem_dir $O/$4 ${5:+--field $5} 2>&1 | grep -v Warning | tail -1
}
for ck in $QR/final $M/qa_C_from1400/final; do
  qa $ck qca_test_refk10 data/processed/pisco_qca_test1000.jsonl qca_test
  qa $ck swap_sub_refk10 data/processed/qca_swap_test1000.jsonl swap_sub
  qa $ck swap_org_refk10 data/processed/qca_swap_test1000.jsonl swap_org org_context
done
echo "[$(date '+%F %T')] qa refined done"
