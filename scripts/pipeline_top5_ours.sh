#!/bin/bash
# 2026-11-12: top-5 training, as PISCO: every training question with PISCO's 5 retrieved documents (its finetuning
# data), Qwen3.5-4B teacher answers from the 5 raw documents (distillation), PISCO-like (setup D) from recon/step-1400,
# same steps / lr / effective batch (4 x 32 = 128) as the 1-passage model. Then evaluation: top 5 (Fresh / Web QA /
# Swap-Sub, gold + 4 BM25 distractors) and top 1, unrefined and refined (K=10, lr 1e-2, original generator).
# (Runs under the name scripts/pipeline_top5_ours.sh so that the trade-off grid's requeue keeps waiting for it.)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed; Q=$M/qa_D_distill_top5_from1400
T=$D/qa_teacher_Qwen3.5-4B_top5
log() { echo "[$(date '+%F %T')] $*"; }
# retry after OOM at batch 4 (5 passages x 4 questions): batch 2 x 64, same effective batch; runs after NQ-Org
while pgrep -f "^bash scripts/pipeline_top5_ours.sh.nqorg" >/dev/null; do sleep 60; done
log "teacher (5 raw documents)"
[ -f ${T}_train44800.jsonl ] || $PY scripts/qa_teacher.py --data $D/pisco_qca_train_top5.jsonl --n 44800 --multi_doc --out ${T}_train44800.jsonl 2>&1 | grep -E "eta|Error|Traceback" | tail -2
[ -f ${T}_val500.jsonl ] || $PY scripts/qa_teacher.py --data $D/pisco_qca_val_top5.jsonl --n 500 --multi_doc --out ${T}_val500.jsonl 2>&1 | grep -E "Error|Traceback"
cat ${T}_train44800.jsonl ${T}_val500.jsonl > ${T}_train44800_val500.jsonl
log "train"
[ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup D --init $M/recon/step-1400 \
    --train $D/pisco_qca_train_top5.jsonl --val $D/pisco_qca_val_top5.jsonl --n_train 44800 --max_steps 350 \
    --eval_steps 70 --save_steps 70 --batch_size 2 --grad_accum 64 --answers ${T}_train44800_val500.jsonl --seed 0 \
    --multi_doc --out $Q > logs/Qwen3.5-4B_Qwen3.5-4B_qa_D_distill_top5_from1400.log 2>&1
[ -d $Q/final ] || { log "training failed"; exit 1; }
Q=$Q/final
for s in fresh5_test webqa5v2_test1000 swap5_test; do
  case $s in fresh5_test) name=fresh_top5;; webqa5v2_test1000) name=webqa_top5;; swap5_test) name=swap_top5;; esac
  log "top5 $s"
  [ -f $Q/qa_eval/$name.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl --name $name 2>&1 | grep -E "questions|Error|Traceback" | tail -2
  mem=$Q/refined_k10_passages/$s
  [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $D/passages_$s.jsonl --steps 10 --lr 1e-2 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
  [ -f $Q/qa_eval/${name}_refk10.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl --name ${name}_refk10 --mem_dir $mem 2>&1 | grep -E "questions|Error|Traceback" | tail -2
done
for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl" "fresh1000 $D/fresh_test1000.jsonl"; do
  read name data <<< "$t"
  log "top1 $name"
  [ -f $Q/qa_eval/$name.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name $name --data $data 2>&1 | grep -v Warning | tail -1
  mem=$Q/refined_k10/$name
  [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $data --steps 10 --batch_size 16 --shard_size 1008 \
      --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
  [ -f $Q/qa_eval/${name}_refk10.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name ${name}_refk10 --data $data --mem_dir $mem 2>&1 | grep -v Warning | tail -1
done
log "top5 training done"
