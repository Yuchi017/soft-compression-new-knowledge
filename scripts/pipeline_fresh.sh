#!/bin/bash
# Post-cutoff Wikipedia QA (Fresh): questions -> judge -> pool -> closed-book filter (Qwen, Llama) -> 1,000 questions,
# then every system on it: our Qwen and Llama models (closed-book, uncompressed, zero-shot and the three regimes, each
# with and without K=10 refinement, as scripts/pipeline_llama3b_webqa.sh), PISCO (gold passage, K=50) and xRAG
# (gold passage, lr 3, K=20). Progress: logs/pipeline_fresh.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}; PYC=${PY_PISCO:-python}
F=data/fresh
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3687692 2>/dev/null; do sleep 60; done  # after scripts/fresh_collect.py
log "passages: $(wc -l < $F/passages.jsonl)"
[ -s $F/candidates.jsonl ] || { log "questions"; python3 scripts/gen_webqa.py --data $F/passages.jsonl --version 3 --workers 8 --out $F/candidates.jsonl 2>&1 | tail -2; }
[ -s $F/judged.jsonl ] || { log "judge"; python3 scripts/judge_webqa.py --data $F/candidates.jsonl --workers 8 --out $F/judged.jsonl 2>&1 | tail -2; }
log "pool"; $PYT scripts/fresh_build.py --stage pool
while kill -0 3604055 2>/dev/null; do sleep 60; done  # GPU: after scripts/pipeline_cont_recon.sh
log "closed-book filter"
$PYT scripts/closed_book.py --data $F/pool.jsonl --name fresh_pool 2>&1 | grep -v Warning | tail -1
$PYT scripts/closed_book.py --backbone unsloth/Llama-3.2-3B-Instruct --data $F/pool.jsonl --name fresh_pool 2>&1 | grep -v Warning | tail -1
$PYT scripts/fresh_build.py --stage final
[ -s data/processed/fresh_test1000.jsonl ] || { log "no test set, abort"; exit 1; }

W=data/processed/fresh_test1000.jsonl
for B in Qwen/Qwen3.5-4B unsloth/Llama-3.2-3B-Instruct; do
  b=${B##*/}; M=ckpt/${b}_${b}
  R=$M/recon/step-1400
  FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
  qa() {  # ckpt name [mem_dir] [extra]
    [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
    $PYT scripts/qa_eval.py --ckpt $1 --name $2 --data $W ${3:+--mem_dir $3} "${@:4}" 2>&1 | grep --line-buffered -v Warning | tail -1
  }
  ref() {  # ckpt [extra]
    [ -f $1/refined_k10/fresh1000/meta.json ] || $PYT scripts/refine_dump.py --ckpt $1 --data $W --steps 10 --batch_size 16 \
      --shard_size 1008 --check 200 --out $1/refined_k10/fresh1000 "${@:2}" 2>&1 | grep --line-buffered -E "check|Error"
  }
  log "$b"
  [ -f $M/closed_book/qa_eval/fresh1000.summary.json ] || $PYT scripts/closed_book.py --backbone $B --data $W \
    --name fresh1000 2>&1 | grep -v Warning | tail -1
  qa $M/uncompressed fresh1000 "" --uncompressed $B
  ref $R; ref $FB; ref $FD --original_generator
  qa $R fresh1000; qa $R fresh1000_refk10 $R/refined_k10/fresh1000
  for X in $FB $FC $FD; do
    qa $X fresh1000
    mem=$X/refined_k10/fresh1000; [ $X = $FC ] && mem=$R/refined_k10/fresh1000
    qa $X fresh1000_refk10 $mem
  done
done
log "PISCO"
[ -f results/pisco_gold/fresh_k50.summary.json ] || $PYC scripts/pisco_webqa5.py --data data/processed/pisco_gold_fresh.jsonl \
  --steps 50 --snap 10 --lr 1e-2 --batch_size 16 --check 100 --out_dir results/pisco_gold --name fresh_k50 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -14
log "xRAG"
[ -f results/xrag_gold/fresh_lr3_k20.summary.json ] || $PYT scripts/xrag_eval.py --data data/processed/pisco_gold_fresh.jsonl \
  --steps 20 --lr 3 --out_dir results/xrag_gold --name fresh_lr3_k20 2>&1 | grep --line-buffered -v -i warn | tail -12
log done
