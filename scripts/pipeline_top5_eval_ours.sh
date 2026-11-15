#!/bin/bash
# 2026-11-12: our PISCO-like Qwen models (8, then 4 and 24 vectors) with 5 passages per question (gold + 4 BM25
# distractors): Fresh, Web QA, Swap-Sub top 5, unrefined and refined (K=10, per-passage refinement, original generator;
# lr as chosen on Web QA dev: 8 -> 1e-2, 4 and 24 -> 3e-2). No retraining: the readers were trained on one passage.
# Runs after the interference test, alongside the trade-off grid. Log: logs/pipeline_top5_ours.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
# run alone: hold the trade-off grid's scheduler (its current job finishes, no new one starts) and resume it at the end
G=3864063; kill -STOP $G; trap 'kill -CONT $G; echo "[$(date "+%F %T")] grid resumed"' EXIT
while pgrep -f "^${PY_TRAIN:-python} scripts/(refine_dump|qa_eval).py" >/dev/null; do sleep 20; done
log "GPU free, starting"
# first: Fresh (top 1) for 4 and 24 vectors, unrefined and K=10 lr 3e-2 (for the cost slide)
for m in qa_D_distill_mem4_from1400 qa_D_distill_mem24_from1400; do
  Q=$M/$m/final; mem=$Q/refined_k10_lr3e-2/fresh1000
  log "$m fresh1000"
  [ -f $Q/qa_eval/fresh1000.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name fresh1000 --data $D/fresh_test1000.jsonl 2>&1 | grep -v Warning | tail -1
  [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $D/fresh_test1000.jsonl --steps 10 --lr 3e-2 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
  [ -f $Q/qa_eval/fresh1000_refk10_lr3e-2.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name fresh1000_refk10_lr3e-2 \
      --data $D/fresh_test1000.jsonl --mem_dir $mem 2>&1 | grep -v Warning | tail -1
done
declare -A LR=([qa_D_distill_from1400]=1e-2 [qa_D_distill_mem4_from1400]=3e-2 [qa_D_distill_mem24_from1400]=3e-2)
for m in qa_D_distill_from1400 qa_D_distill_mem4_from1400 qa_D_distill_mem24_from1400; do
  Q=$M/$m/final; lr=${LR[$m]}
  for s in fresh5_test webqa5v2_test1000 swap5_test; do
    case $s in fresh5_test) name=fresh_top5;; webqa5v2_test1000) name=webqa_top5;; swap5_test) name=swap_top5;; esac
    log "$m $s unrefined"
    [ -f $Q/qa_eval/$name.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl --name $name 2>&1 | grep -E "questions|Error|Traceback" | tail -3
    mem=$Q/refined_k10_lr${lr}_passages/$s
    log "$m $s refine passages (lr $lr)"
    [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $D/passages_$s.jsonl --steps 10 --lr $lr \
        --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep -E "Error|Traceback"
    [ -f $Q/qa_eval/${name}_refk10.summary.json ] || $PY scripts/qa_eval_multi.py --ckpt $Q --data $D/$s.jsonl \
        --name ${name}_refk10 --mem_dir $mem 2>&1 | grep -E "questions|Error|Traceback" | tail -3
  done
done
log "top5 ours done"
