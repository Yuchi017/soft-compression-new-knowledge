#!/bin/bash
# PISCO plug-in test (no finetuning): original vectors (step 0) vs refined (10 / 30 steps, lr 1e-1) + raw-text upper bound.
# Clean test sets for PISCO: NQ dev (all 1681, gold passage) and TriviaQA KILT dev (1000 random, seed 0).
# Starts after the val-200 run (pid 3686341); K is chosen on val, both steps are reported on test.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
PY=${PY_PISCO:-python}
while kill -0 3686341 2>/dev/null; do sleep 30; done
echo "[$(date '+%F %T')] val done; NQ dev"
$PY scripts/pisco_refine_eval.py --data data/processed/nq.jsonl --field passage --n 1681 --steps 0,10,30 --lr 1e-1 --name nq_dev_lr1e-1 2>&1 | grep -v -i warn
echo "[$(date '+%F %T')] TriviaQA"
$PY scripts/pisco_refine_eval.py --data data/processed/triviaqa_test.jsonl --n 1000 --steps 0,10,30 --lr 1e-1 --name triviaqa1000_lr1e-1 2>&1 | grep -v -i warn
echo "[$(date '+%F %T')] done"
