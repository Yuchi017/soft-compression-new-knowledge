#!/bin/bash
# Plan A: entity-weighted reconstruction loss (entity tokens x3), continued from recon/step-1050 on Wikipedia with the
# same budget and LR segment as recon_mix_from1050 / recon_swap_from1050; generator frozen. Compare with recon/step-1400.
# Then the fixed tests (qca, finefineweb, answer swap org/sub) and the error analysis. Progress: logs/pipeline_entw.log
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
PY=${PY_TRAIN:-python}
GPU=${GPU:-1}
echo "[$(date '+%F %T')] train recon_entw3_from1050"
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train.py --stage recon --init $M/recon/step-1050 \
  --train data/processed/pisco_qca_train.jsonl --n_train 44800 --entity_weight 3 \
  --lr 3.2919e-5 --warmup 0 --max_steps 475 --stop_at 350 --eval_steps 70 --save_steps 70 \
  --out $M/recon_entw3_from1050 > logs/Qwen3.5-4B_Qwen3.5-4B_recon_entw3_from1050.log 2>&1
echo "[$(date '+%F %T')] tests"
TAG=_entw GPU=$GPU P=1 scripts/run_recon_tests.sh $M/recon_entw3_from1050/final > logs/recon_tests_entw.log 2>&1
for t in qca_test finefineweb_test; do
  $PY scripts/recon_errors.py --test $t --tag _entw3 $M/recon/step-1050 $M/recon/step-1400 $M/recon_entw3_from1050/final \
    > logs/recon_errors_entw3_$t.log 2>&1
done
echo "[$(date '+%F %T')] done"
