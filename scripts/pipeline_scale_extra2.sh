#!/bin/bash
# PISCO-like (qa_D) new-only scaling points (appendix): Swap 1k-20,580 (checkpoints of one run). Same runner as
# scripts/pipeline_scale_extra.sh. Run as the last step of scripts/pipeline_lr_sweep.sh. Log: logs/pipeline_scale_extra2.log
cd "$(dirname "$0")/.."
N=data/newdata
R=$(mktemp)
cat > $R <<ROWS
D swap  $N/swap_new20580.jsonl  322 8   $N/teacher_swap_all20580_clean.jsonl newdata_swap_new20580_D 8,40,80,120,160
ROWS
bash scripts/pipeline_scale_extra.sh $R
rm -f $R
