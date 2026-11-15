#!/bin/bash
# 3x3 (reconstruction strategy x QA regime), my_own column: QA setup C (compressor frozen, decoder LoRA trained) from
# the two new reconstruction checkpoints. The QA decoder LoRA continues from the reconstruction-trained decoder LoRA
# (loaded with --init). Same data / steps / LR as qa_C_distill_from1400.
# Refinement reader = the reconstruction checkpoint's decoder (the reader the vectors were trained for).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
T=$D/pisco_qca_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
for t in "recon_dec_from1050 qa_C_distill_fromdec" "recon_joint_from1050 qa_C_distill_fromjoint"; do
  set -- $t
  R=$M/$1/final
  Q=$M/$2
  log train $2
  [ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $R --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $Q > logs/Qwen3.5-4B_Qwen3.5-4B_$2.log 2>&1
  [ -d $Q/final ] || { log "training $2 failed, abort"; exit 1; }
  grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_$2.log | tr '\n' ' '; echo
  log refine qca_test with the reconstruction reader of $1
  [ -f $R/refined_k10/qca_test/meta.json ] || $PY scripts/refine_dump.py --ckpt $R --data $T --steps 10 \
    --batch_size 16 --shard_size 1008 --check 200 --out $R/refined_k10/qca_test 2>&1 | grep -E "check|Error"
  $PY scripts/qa_eval.py --ckpt $Q/final --name qca_test --data $T 2>&1 | tail -1
  $PY scripts/qa_eval.py --ckpt $Q/final --name qca_test_refk10 --data $T --mem_dir $R/refined_k10/qca_test 2>&1 | tail -1
done
log done
