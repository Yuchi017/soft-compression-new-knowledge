#!/bin/bash
# Masked-loss refinement for Joint (Qwen): start = Joint's own compressor, loss through the original generator
# (decoder LoRA off), K=10, lr 1e-2, read by the Joint reader. Same question as pipeline_refine_masked.sh on a start
# the original generator cannot read (full-loss refinement: Wiki .761 -> .785, Swap-Sub .370 -> .442).
# Called at the end of scripts/pipeline_paper_queue2.sh.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
FD=$M/qa_D_distill_from1400/final
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }

for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl"; do
  read name data <<< "$t"
  for part in entity nonentity random; do
    O=$FD/refined_k10_$part/$name
    log "Joint $name $part"
    [ -f $O/meta.json ] || $PY scripts/refine_masked.py --ckpt $FD --data $data --part $part --original_generator \
      --out $O 2>&1 | grep -E "stored|Error"
    [ -f $FD/qa_eval/${name}_refk10_$part.summary.json ] || $PY scripts/qa_eval.py --ckpt $FD --name ${name}_refk10_$part \
      --data $data --mem_dir $O 2>&1 | grep --line-buffered -v Warning | tail -1
  done
done
log done
