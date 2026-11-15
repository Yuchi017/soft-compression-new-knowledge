#!/bin/bash
# 2026-11-12: top-5 training (as scripts/pipeline_top5_ours.sh) for the 4- and 24-vector PISCO-like models, from
# recon_mem{4,24}/step-1400; same teacher labels. Runs last: after the top-5 8-vector run, the trade-off grid and the
# interference test. Batch 2 x 64 (falls back to 1 x 128 on failure). Log: logs/pipeline_top5_mem424.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed
T=$D/qa_teacher_Qwen3.5-4B_top5
log() { echo "[$(date '+%F %T')] $*"; }
sleep 120
while pgrep -f "^bash scripts/(pipeline_top5_ours|requeue_grid_after_top5|pipeline_tradeoff_grid|run_interference)" >/dev/null; do sleep 60; done
for n in 4 24; do
Q=$M/qa_D_distill_top5_mem${n}_from1400
log "mem$n train"
for bs in "2 64" "1 128"; do
  read b a <<< "$bs"
  [ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup D --init $M/recon_mem$n/step-1400 \
    --train $D/pisco_qca_train_top5.jsonl --val $D/pisco_qca_val_top5.jsonl --n_train 44800 --max_steps 350 \
    --eval_steps 70 --save_steps 70 --batch_size $b --grad_accum $a --answers ${T}_train44800_val500.jsonl --seed 0 \
    --multi_doc --out $Q > logs/Qwen3.5-4B_Qwen3.5-4B_qa_D_distill_top5_mem${n}_from1400.log 2>&1
  [ -d $Q/final ] && break
  log "mem$n training failed at batch $b"; [ -d $Q ] && mv $Q ${Q}_fail_bs$b
done
[ -d $Q/final ] || { log "mem$n training failed"; continue; }
Q=$Q/final
for s in fresh5_test webqa5v2_test1000 swap5_test; do
  case $s in fresh5_test) name=fresh_top5;; webqa5v2_test1000) name=webqa_top5;; swap5_test) name=swap_top5;; esac
  log "mem$n top5 $s"
  [ -f $Q/qa_eval/$name.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl --name $name 2>&1 | grep -E "questions|Error|Traceback" | tail -2
  mem=$Q/refined_k10_passages/$s
  [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $D/passages_$s.jsonl --steps 10 --lr 1e-2 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
  [ -f $Q/qa_eval/${name}_refk10.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl --name ${name}_refk10 --mem_dir $mem 2>&1 | grep -E "questions|Error|Traceback" | tail -2
done
for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl" "fresh1000 $D/fresh_test1000.jsonl"; do
  read name data <<< "$t"
  log "mem$n top1 $name"
  [ -f $Q/qa_eval/$name.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name $name --data $data 2>&1 | grep -v Warning | tail -1
  mem=$Q/refined_k10/$name
  [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $data --steps 10 --batch_size 16 --shard_size 1008 \
      --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
  [ -f $Q/qa_eval/${name}_refk10.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name ${name}_refk10 --data $data --mem_dir $mem 2>&1 | grep -v Warning | tail -1
done
log "mem$n done"
done
log "top5 mem4/24 done"
