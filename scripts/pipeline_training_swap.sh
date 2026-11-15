#!/bin/bash
# Swap-Sub rows of the training-variants figure (paper Sec. 6.5), after scripts/pipeline_llama3b_webqa.sh:
# FC trained on refined vectors, FC trained on gold answers (on original / refined vectors), FG trained with
# reconstruction (own refinement, K=10), Joint +140 steps on original / refined vectors. Refined vectors as in the
# Wiki evaluation of each model. Progress: logs/pipeline_training_swap.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
S=data/processed/qca_swap_v2_test1000.jsonl
RM=$M/recon/step-1400/refined_k10/swap2_sub; DM=$M/qa_D_distill_from1400/final/refined_k10/swap2_sub
FBR=$M/qa_B_distill_recon1_from1400/final
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # ckpt name [mem_dir]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $1 $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $S ${3:+--mem_dir $3} 2>&1 | grep --line-buffered -v Warning | tail -1
}
while kill -0 3727523 2>/dev/null; do sleep 60; done
log "FC variants"
qa $M/qa_R_distill_from1400/final swap2_sub_refk10 $RM
qa $M/qa_C_from1400/final swap2_sub
qa $M/qa_C_from1400/final swap2_sub_refk10 $RM
qa $M/qa_C_refk10_from1400/final swap2_sub_refk10 $RM
log "FG + reconstruction"
[ -f $FBR/refined_k10/swap2_sub/meta.json ] || $PY scripts/refine_dump.py --ckpt $FBR --data $S --steps 10 --batch_size 16   --shard_size 1008 --check 200 --out $FBR/refined_k10/swap2_sub 2>&1 | grep --line-buffered -E "check|Error"
qa $FBR swap2_sub
qa $FBR swap2_sub_refk10 $FBR/refined_k10/swap2_sub
log "Joint +140 steps"
qa $M/qa_Dcont_distill/final swap2_sub
qa $M/qa_Dcont_distill/final swap2_sub_refk10 $DM
qa $M/qa_DR_distill/final swap2_sub_refk10 $DM
log "done"
