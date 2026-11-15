#!/bin/bash
# Does the distortion pattern depend on freezing the generator during reconstruction training?
# Two ablations continued from recon/step-1050 with the same budget and LR segment as recon_entw3_from1050 /
# recon_mix_from1050 (compare with recon/step-1400):
#   recon_dec_from1050   : decoder LoRA learns, compressor + connector frozen at step-1050
#   recon_joint_from1050 : compressor + connector + decoder LoRA learn together
# Tests: qca_test and finefineweb_test reconstruction (swap waits for swap v2), then the error analysis.
# Starts after scripts/pipeline_qa_DR2.sh (pid 3040954). Progress: logs/pipeline_recon_dec.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
PY=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3040954 2>/dev/null; do sleep 60; done
for t in "recon_dec_from1050 decoder" "recon_joint_from1050 both"; do
  set -- $t
  log train $1
  [ -d $M/$1/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage recon --init $M/recon/step-1050 --recon_train $2 \
    --train $D/pisco_qca_train.jsonl --n_train 44800 \
    --lr 3.2919e-5 --warmup 0 --max_steps 475 --stop_at 350 --eval_steps 70 --save_steps 70 \
    --out $M/$1 > logs/Qwen3.5-4B_Qwen3.5-4B_$1.log 2>&1
  [ -d $M/$1/final ] || { log "training $1 failed, abort"; exit 1; }
  for s in "qca_test $D/pisco_qca_test1000.jsonl" "finefineweb_test $D/finefineweb_test1000.jsonl"; do
    set -- $1 $s
    [ -f $M/$1/final/recon_eval/$2.summary.json ] || $PY scripts/recon_eval.py --ckpt $M/$1/final --data $3 --name $2 2>&1 | grep "$2 ("
  done
done
for t in qca_test finefineweb_test; do
  $PY scripts/recon_errors.py --test $t --tag _dec $M/recon/step-1400 $M/recon_dec_from1050/final $M/recon_joint_from1050/final \
    > logs/recon_errors_dec_$t.log 2>&1
done
log done
