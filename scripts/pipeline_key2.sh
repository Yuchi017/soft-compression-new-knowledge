#!/bin/bash
# Reserved key-number vectors: last 2 of 8 <MEM> store the passage's digit strings (+ auxiliary listing loss),
# continued from recon/step-1050 on Wikipedia with the same budget and LR segment as the other continuations;
# generator frozen. Then the qca test and the word-level error comparison. Progress: logs/pipeline_key2.log
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
PY=${PY_TRAIN:-python}
GPU=${GPU:-1}
echo "[$(date '+%F %T')] train recon_key2_from1050"
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=$GPU $PY scripts/train.py --stage recon --init $M/recon/step-1050 \
  --train data/processed/pisco_qca_train.jsonl --n_train 44800 --n_key_mem 2 \
  --lr 3.2919e-5 --warmup 0 --max_steps 475 --stop_at 350 --eval_steps 70 --save_steps 70 \
  --out $M/recon_key2_from1050 > logs/Qwen3.5-4B_Qwen3.5-4B_recon_key2_from1050.log 2>&1
echo "[$(date '+%F %T')] qca test"
CUDA_VISIBLE_DEVICES=$GPU $PY scripts/recon_eval.py --ckpt $M/recon_key2_from1050/final \
  --data data/processed/pisco_qca_test1000.jsonl --name qca_test > logs/recon_tests_key2.log 2>&1
$PY scripts/word_errors.py --test qca_test --label "step-1400" $M/recon/step-1400 --label "實體加權 ×3" $M/recon_entw3_from1050/final \
  --label "數字專用 MEM ×2" $M/recon_key2_from1050/final --label "24 MEM" $M/recon_mem24/final > logs/word_errors_key2.log 2>&1
echo "[$(date '+%F %T')] done"
