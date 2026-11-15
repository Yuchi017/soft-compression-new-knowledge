#!/bin/bash
# PISCO: teacher answers -> refine (K=30, lr 1e-1; chosen on val200) -> finetune decoder LoRA on original (ft_orig)
# vs refined (ft_ref) vectors, same 12,800 rows x 2 epochs (200 steps, batch 128) -> test on NQ dev + TriviaQA 1000.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_PISCO:-python}
C=ckpt/pisco-mistral_pisco-mistral
R=$C/refined_k30
D=data/processed
T=$D/pisco_teacher
log() { echo "[$(date '+%F %T')] $*"; }
set -e
log teacher
[ -f ${T}_train12800.jsonl ] || $PY scripts/pisco_qa.py teacher --data $D/pisco_qca_train.jsonl --n 12800 --out ${T}_train12800.jsonl
[ -f ${T}_val500.jsonl ] || $PY scripts/pisco_qa.py teacher --data $D/pisco_qca_val.jsonl --n 500 --out ${T}_val500.jsonl
log refine val / test / train
$PY scripts/pisco_qa.py refine --data $D/pisco_qca_val.jsonl --n 500 --out $R/val
$PY scripts/pisco_qa.py refine --data $D/nq.jsonl --out $R/nq_dev
$PY scripts/pisco_qa.py refine --data $D/triviaqa_test.jsonl --n 1000 --out $R/triviaqa1000
$PY scripts/pisco_qa.py refine --data $D/pisco_qca_train.jsonl --n 12800 --out $R/train
for v in mem0 mem; do
  out=$C/ft_orig; [ $v = mem ] && out=$C/ft_ref
  log train $out
  [ -f $out/lora_final.pt ] || $PY scripts/pisco_qa.py train --data $D/pisco_qca_train.jsonl --n 12800 --teacher ${T}_train12800.jsonl \
      --val_data $D/pisco_qca_val.jsonl --val_n 500 --val_teacher ${T}_val500.jsonl --mem_dir $R/train --val_mem_dir $R/val \
      --vec $v --out $out
done
log eval
$PY scripts/pisco_qa.py eval --data $D/nq.jsonl --mem_dir $R/nq_dev --name nq_dev --lora $C/ft_orig/lora_final.pt $C/ft_ref/lora_final.pt
$PY scripts/pisco_qa.py eval --data $D/triviaqa_test.jsonl --n 1000 --mem_dir $R/triviaqa1000 --name triviaqa1000 --lora $C/ft_orig/lora_final.pt $C/ft_ref/lora_final.pt
log done
