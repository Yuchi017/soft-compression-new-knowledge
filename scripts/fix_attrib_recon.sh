#!/bin/bash
# What does refinement fix vs what does training fix (Swap, Qwen)? Rewrites of each substituted passage by the
# original generator from: base compressor, base+refine K=10, new-data-trained compressor (5k new / 5k mix), and
# trained+refine. answer_kept per passage = is the substitute still in the vectors (distortion vs readout).
# Analysis: scripts/fix_attrib.py. Log: logs/fix_attrib_recon.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; DATA=data/processed/qca_swap_v2_test1000.jsonl
for c in qa_B_distill_from1400 newdata_swap_new_B newdata_swap_mix_B qa_D_distill_from1400 newdata_swap_new_D newdata_swap_mix_D; do
  F=$M/$c/final; ext=""; case $c in *D*) ext=--original_generator;; esac
  [ -f $F/recon_eval/swap2_sub_og.summary.json ] || $PYT scripts/recon_eval.py --ckpt $F --data $DATA --name swap2_sub_og $ext 2>&1 | grep -v Warning | tail -1
  [ -f $F/recon_eval/swap2_sub_refk10_og.summary.json ] || $PYT scripts/recon_eval.py --ckpt $F --data $DATA --name swap2_sub_refk10_og \
    --mem_dir $F/refined_k10/swap2_sub $ext 2>&1 | grep -v Warning | tail -1
done
echo done
