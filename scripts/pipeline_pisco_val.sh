#!/bin/bash
# PISCO refinement on 200 val passages, lr 1e-1 (lr sweep on 32), probes at 0/10/30 steps + raw-text upper bound.
# pisco_qca_val = PISCO training questions -> used only to choose K; final numbers on NQ dev / TriviaQA.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1
${PY_PISCO:-python} scripts/pisco_refine_eval.py --data data/processed/pisco_qca_val.jsonl \
    --n 200 --steps 0,10,30 --lr 1e-1 --name val200_lr1e-1
