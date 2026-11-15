#!/bin/bash
# After the current reconstruction tests: train Wikipedia + substitution mix from step 1050 (same budget and LR
# segment as recon_mix_from1050), then run the fixed 1000-item tests on it. Progress: logs/pipeline_swapmix.log
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
until grep -q "done" logs/recon_tests.log; do sleep 60; done
echo "[$(date '+%F %T')] train recon_swap_from1050"
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 ${PY_TRAIN:-python} scripts/train.py --stage recon \
  --init $M/recon/step-1050 --train data/processed/recon_swapmix_train.jsonl --val data/processed/recon_swapmix_val.jsonl \
  --lr 3.2919e-5 --warmup 0 --max_steps 475 --stop_at 350 --eval_steps 70 --save_steps 70 \
  --out $M/recon_swap_from1050 > logs/Qwen3.5-4B_Qwen3.5-4B_recon_swap_from1050.log 2>&1
echo "[$(date '+%F %T')] tests"
GPU=2 scripts/run_recon_tests.sh $M/recon_swap_from1050/final > logs/recon_tests_swap.log 2>&1
${PY_TRAIN:-python} scripts/summarize_recon.py $M/recon/step-1050 $M/recon/step-1400 \
  $M/recon_mix_from1050/final $M/recon_swap_from1050/final
echo "[$(date '+%F %T')] done"
