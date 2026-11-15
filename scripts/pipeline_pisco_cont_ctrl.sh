#!/bin/bash
# Control for the PISCO continued training (as the Wiki-only branch of our models): the same 475 steps x 128 rows,
# lr 1e-4 to 0, but both halves from PISCO's own training questions: the 30,400 mixed into the new-kind runs plus the
# next 30,400 of the same seeded order (data/newdata/pisco_qca_extra30400.jsonl, Mistral teacher answers generated
# here). Evals at the same steps on Swap-Sub and Web QA (refined lr 3e-2, K=10, snapshot 5) and NQ dev (compressed).
# Log: logs/pipeline_pisco_cont_ctrl.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_PISCO:-python}
N=data/newdata; D=data/processed; C=ckpt/pisco-mistral_cont; R=results/pisco_cont; out=$C/pisco_only
log() { echo "[$(date '+%F %T')] $*"; }
log "teacher answers for the extra PISCO questions"
[ -f $N/pisco_teacher_qca_extra30400.jsonl ] || $PY scripts/pisco_qa.py teacher --data $N/pisco_qca_extra30400.jsonl --batch_size 64 \
  --out $N/pisco_teacher_qca_extra30400.jsonl 2>&1 | grep -E "teacher [0-9]+/|Error" | awk 'NR%50==1'
[ -f $N/pisco_teacher_qca_extra30400.jsonl ] || { log "teacher failed"; exit 1; }
log "train $out"
[ -f $out/final/lora.pt ] || PYTHONUNBUFFERED=1 $PY scripts/pisco_qa.py train_full --data $N/pisco_qca_extra30400.jsonl \
  --mix_data $D/pisco_qca_train.jsonl --mix_n 30400 --micro_batch 4 \
  --teacher $N/pisco_teacher_qca_extra30400.jsonl $N/pisco_teacher_qca_train30400.jsonl --out $out 2>&1 \
  | grep -v -i -E "warn|Loading|embeddings|adapter|nb param" > logs/pisco_cont_pisco_only.log
[ -f $out/final/lora.pt ] || { log "training failed"; exit 1; }
for s in step-16 step-80 step-160 step-240 step-352 final; do
  log "eval $out/$s"
  for k in swap webqa; do
    [ -f $R/pisco_only_${s}_${k}.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_$k.jsonl --steps 10 --snap 5 --lr 3e-2 \
      --batch_size 16 --check 0 --no_text --lora $out/$s/lora.pt --out_dir $R --name pisco_only_${s}_${k} 2>&1 | grep -E "^1000/|Error" | tail -1
  done
  [ -f $R/pisco_only_${s}_nqdev.summary.json ] || $PY scripts/pisco_webqa5.py --data $D/pisco_gold_nqdev1000.jsonl --steps 0 \
    --batch_size 16 --check 0 --no_text --lora $out/$s/lora.pt --out_dir $R --name pisco_only_${s}_nqdev 2>&1 | grep -E "^1000/|Error" | tail -1
done
log "pisco ctrl done"
