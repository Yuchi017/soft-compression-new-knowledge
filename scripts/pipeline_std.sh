#!/bin/bash
# Part 1 standard benchmarks (scripts/build_std.py; gold passage, decontaminated, 1,000 each) for Qwen: closed-book,
# uncompressed, zero-shot and the three regimes, each with and without refinement (K=10, original generator, own
# compressor start; Frozen-Comp reads the recon checkpoint's refined vectors), as for Web QA.
# Runs after scripts/pipeline_cramming.sh. Progress: logs/pipeline_std.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3759642
3770997 2>/dev/null; do sleep 60; done
for name in nq popqa nqswap; do
  W=data/processed/std_${name}_test1000.jsonl
  qa() {  # ckpt name [mem_dir] [extra]
    [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
    $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $W ${3:+--mem_dir $3} "${@:4}" 2>&1 | grep --line-buffered -v Warning | tail -1
  }
  ref() {  # ckpt [extra]
    [ -f $1/refined_k10/std_$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $1 --data $W --steps 10 --batch_size 16       --shard_size 1008 --check 200 --out $1/refined_k10/std_$name "${@:2}" 2>&1 | grep --line-buffered -E "check|Error"
  }
  log "$name"
  [ -f $M/closed_book/qa_eval/std_$name.summary.json ] || $PY scripts/closed_book.py --data $W --name std_$name 2>&1     | grep -v Warning | tail -1
  qa $M/uncompressed std_$name "" --uncompressed Qwen/Qwen3.5-4B
  ref $R; ref $FB; ref $FD --original_generator
  qa $R std_$name; qa $R std_${name}_refk10 $R/refined_k10/std_$name
  for F in $FB $FC $FD; do
    qa $F std_$name
    mem=$F/refined_k10/std_$name; [ $F = $FC ] && mem=$R/refined_k10/std_$name
    qa $F std_${name}_refk10 $mem
  done
done
log "done"
