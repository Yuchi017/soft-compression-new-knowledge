#!/bin/bash
# PISCO continued training (ACL version of the branch experiment, on the published compressor): both adapters of
# naver/pisco-mistral trained further for 475 steps x 128 rows, half new-kind (Swap: data/newdata/swap_new20580,
# Web QA: data/newdata/webqa_newbig) and half PISCO's own training questions (pisco_qca_train, 30,400 rows), lr 1e-4
# linear decay to 0. Targets: Mistral-7B-Instruct (adapters off) answering from the raw passage in PISCO's prompt
# (PISCO's recipe; scripts/pisco_qa.py teacher). Eval at steps 16/80/160/240/352/final on the target gold-passage set
# compressed and refined (lr 3e-2, K=10, snapshot at 5) and on NQ dev (1,000, familiar data, compressed only);
# Fresh at the final step. Step 0 = results/pisco_gold/*_lr3e-2_k10. Log: logs/pipeline_pisco_cont.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_PISCO:-python}
N=data/newdata; D=data/processed; C=ckpt/pisco-mistral_cont; R=results/pisco_cont
log() { echo "[$(date '+%F %T')] $*"; }
set -e
mkdir -p $C $R

log "smoke test"
if [ ! -f $C/smoke/final/lora.pt ]; then
  $PY scripts/pisco_qa.py teacher --data $N/swap_new20580.jsonl --n 32 --batch_size 32 --out $C/smoke/teacher_new.jsonl 2>&1 | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" | tail -2
  $PY scripts/pisco_qa.py teacher --data $D/pisco_qca_train.jsonl --n 32 --batch_size 32 --out $C/smoke/teacher_mix.jsonl 2>&1 | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" | tail -2
  $PY scripts/pisco_qa.py train_full --data $N/swap_new20580.jsonl --n 32 --mix_data $D/pisco_qca_train.jsonl --mix_n 32 \
    --teacher $C/smoke/teacher_new.jsonl $C/smoke/teacher_mix.jsonl --batch_size 32 --micro_batch 4 --max_steps 3 --save_steps 2 \
    --out $C/smoke 2>&1 | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" | tail -6
  $PY scripts/pisco_webqa5.py --data $D/pisco_gold_swap.jsonl --n 32 --steps 2 --lr 3e-2 --batch_size 16 --check 0 --no_text \
    --lora $C/smoke/final/lora.pt --out_dir $C/smoke --name eval 2>&1 | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" | tail -4
fi
[ -f $C/smoke/eval.summary.json ] || { log "smoke test failed"; exit 1; }

log "teacher answers"
[ -f $N/pisco_teacher_swap_new20580.jsonl ] || $PY scripts/pisco_qa.py teacher --data $N/swap_new20580.jsonl --batch_size 64 --out $N/pisco_teacher_swap_new20580.jsonl 2>&1 | grep -E "teacher [0-9]+/|Error" | awk 'NR%50==1' 
[ -f $N/pisco_teacher_webqa_newbig.jsonl ] || $PY scripts/pisco_qa.py teacher --data $N/webqa_newbig.jsonl --batch_size 64 --out $N/pisco_teacher_webqa_newbig.jsonl 2>&1 | grep -E "teacher [0-9]+/|Error" | awk 'NR%50==1'
[ -f $N/pisco_teacher_qca_train30400.jsonl ] || $PY scripts/pisco_qa.py teacher --data $D/pisco_qca_train.jsonl --n 30400 --batch_size 64 --out $N/pisco_teacher_qca_train30400.jsonl 2>&1 | grep -E "teacher [0-9]+/|Error" | awk 'NR%50==1'

log "base PISCO on NQ dev"
[ -f $R/base_nqdev.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_nqdev1000.jsonl --steps 0 --batch_size 16 --check 0 \
  --out_dir $R --name base_nqdev 2>&1 | tail -1

for t in "swap $N/swap_new20580.jsonl $N/pisco_teacher_swap_new20580.jsonl" "webqa $N/webqa_newbig.jsonl $N/pisco_teacher_webqa_newbig.jsonl"; do
  set -- $t; k=$1; out=$C/${k}_mix
  log "train $out"
  [ -f $out/final/lora.pt ] || PYTHONUNBUFFERED=1 $PY scripts/pisco_qa.py train_full --data $2 --mix_data $D/pisco_qca_train.jsonl --mix_n 30400 --micro_batch 4 \
    --teacher $3 $N/pisco_teacher_qca_train30400.jsonl --out $out 2>&1 | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" > logs/pisco_cont_${k}.log
  [ -f $out/final/lora.pt ] || { log "training failed: $out"; exit 1; }
  for s in step-16 step-80 step-160 step-240 step-352 final; do
    log "eval $out/$s"
    [ -f $R/${k}_mix_${s}_${k}.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_$k.jsonl --steps 10 --snap 5 --lr 3e-2 \
      --batch_size 16 --check 0 --no_text --lora $out/$s/lora.pt --out_dir $R --name ${k}_mix_${s}_${k} 2>&1 | grep -E "^1000/|Error" | tail -1
    [ -f $R/${k}_mix_${s}_nqdev.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_nqdev1000.jsonl --steps 0 \
      --batch_size 16 --check 0 --no_text --lora $out/$s/lora.pt --out_dir $R --name ${k}_mix_${s}_nqdev 2>&1 | grep -E "^1000/|Error" | tail -1
  done
  [ -f $R/${k}_mix_final_fresh.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_fresh.jsonl --steps 10 --snap 5 --lr 3e-2 \
    --batch_size 16 --check 0 --no_text --lora $out/final/lora.pt --out_dir $R --name ${k}_mix_final_fresh 2>&1 | grep -E "^914/|Error" | tail -1
done
log "pisco cont done"
