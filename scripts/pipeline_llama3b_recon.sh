#!/bin/bash
# Second backbone: Llama-3.2-3B-Instruct, reconstruction training of the compressor (generator frozen), same data /
# schedule as Qwen3.5-4B recon (1 epoch, lr 1e-4, batch 8 x 16, 8 <MEM>); step-1400 is the analysed checkpoint.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
echo "[$(date '+%F %T')] train $M/recon"
PYTHONUNBUFFERED=1 $PY scripts/train.py --stage recon --backbone unsloth/Llama-3.2-3B-Instruct --save_steps 175 \
  --eval_steps 175 --out $M/recon > logs/Llama-3.2-3B-Instruct_recon.log 2>&1
echo "[$(date '+%F %T')] done"
