#!/bin/bash
# 24 vectors per passage: Frozen-Comp QA (compressor frozen at recon_mem24/step-1400, decoder LoRA trained; same data,
# steps, distillation targets as qa_C_distill_from1400), then QA with and without refinement (K=10, step-1400 vectors,
# original generator) on Wiki, Swap-Sub and Web QA v2 (1,000 each). Does refinement still help when distortion is
# small, and do 8 refined vectors reach 24 unrefined ones?
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon_mem24/step-1400
Q=$M/qa_C_distill_mem24_from1400
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }

log train $Q
[ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $R --n_train 44800 \
  --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $Q > logs/Qwen3.5-4B_Qwen3.5-4B_qa_C_distill_mem24_from1400.log 2>&1
[ -d $Q/final ] || { log "training failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_C_distill_mem24_from1400.log | tr '\n' ' '; echo

for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
  read name data <<< "$t"
  log "$name"
  [ -f $R/refined_k10/$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $R --data $data --steps 10 --batch_size 16 \
    --shard_size 2048 --check 200 --original_generator --out $R/refined_k10/$name 2>&1 | grep --line-buffered -E "check|Error"
  for v in "$name" "${name}_refk10"; do
    [ -f $Q/final/qa_eval/$v.summary.json ] && continue
    mem=""; [ $v != $name ] && mem="--mem_dir $R/refined_k10/$name"
    $PY scripts/qa_eval.py --ckpt $Q/final --name $v --data $data $mem 2>&1 | grep --line-buffered -v Warning | tail -1
  done
done
log done
