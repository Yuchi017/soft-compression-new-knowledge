#!/bin/bash
# Reader-side check of the frontier finding (section 5): teacher-forced log-probabilities of the gold (and, on
# Swap-Sub, the memorized) answer under the QA reader with unrefined vectors (scripts/reader_margin.py), at
# checkpoints of the long Wiki run (9k, 45k, 195k questions) and at the end of the Swap training curve.
# Run from scripts/pipeline_lr_sweep.sh. Log: logs/pipeline_reader_margin.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; M=ckpt/Qwen3.5-4B_Qwen3.5-4B
for c in qa_D_distill_from1400/step-70 qa_D_distill_from1400/final qa_D_wikimore/final; do
  for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
    set -- $t; $PYT scripts/reader_margin.py --ckpt $M/$c --data $2 --name $1 2>&1 | grep -v -i -E "warn|Loading" | tail -1
  done
done
$PYT scripts/reader_margin.py --ckpt $M/newdata_swap_mix20580_D/final --data $D/qca_swap_v2_test1000.jsonl --name swap2_sub 2>&1 | grep -v -i -E "warn|Loading" | tail -1
echo "[$(date '+%F %T')] reader margin done"
