#!/bin/bash
# 24 vectors per passage for the ICAE-like (setup B) and PISCO-like (setup D) designs (paper todo in sec:ratio): QA
# training from recon_mem24/step-1400 with the same data, steps and distillation targets as the 8-vector models
# (qa_{B,D}_distill_from1400), then QA with and without refinement (K=10, lr 1e-2, original generator, each model's own
# compressor output) on Wiki, Swap-Sub and Web QA (1,000 each). Log: logs/pipeline_mem24_bd.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; R=$M/recon_mem24/step-1400; D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
for S in B D; do
  Q=$M/qa_${S}_distill_mem24_from1400
  log "train $Q"
  [ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup $S --init $R --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $Q > logs/Qwen3.5-4B_Qwen3.5-4B_qa_${S}_distill_mem24_from1400.log 2>&1
  [ -d $Q/final ] || { log "training $S failed"; continue; }
  for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
    read name data <<< "$t"
    log "$S $name"
    [ -f $Q/final/refined_k10/$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q/final --data $data --steps 10 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $Q/final/refined_k10/$name 2>&1 | grep --line-buffered -E "Error"
    for v in "$name" "${name}_refk10"; do
      [ -f $Q/final/qa_eval/$v.summary.json ] && continue
      mem=""; [ $v != $name ] && mem="--mem_dir $Q/final/refined_k10/$name"
      $PY scripts/qa_eval.py --ckpt $Q/final --name $v --data $data $mem 2>&1 | grep --line-buffered -v Warning | tail -1
    done
  done
done
log "mem24 bd done"
