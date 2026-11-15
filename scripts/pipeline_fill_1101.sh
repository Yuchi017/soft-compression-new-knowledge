#!/bin/bash
# Fill the new main table (Swap / NQ-Swap / PopQA / Web QA):
#  1. xRAG on the gold-passage sets of results/pisco_gold (Swap-Sub, NQ-Swap, Web QA; one passage = top-1),
#     lr 3, K=20 as on BERGEN, with raw passage / closed-book and leak (org_answers).
#  2. Llama-3.2-3B on the standard benchmarks (std_{nq,popqa,nqswap}), as scripts/pipeline_std.sh for Qwen.
# Progress: logs/pipeline_fill_1101.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }

for ds in swap nqswap webqa; do
  log "xRAG gold $ds"
  [ -f results/xrag_gold/${ds}_lr3_k20.summary.json ] || $PYT scripts/xrag_eval.py --data $D/pisco_gold_$ds.jsonl \
    --steps 20 --lr 3 --out_dir results/xrag_gold --name ${ds}_lr3_k20 2>&1 | grep --line-buffered -v -i warn | tail -16
done

B=unsloth/Llama-3.2-3B-Instruct
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
R=$M/recon/step-1400
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
for name in nqswap popqa nq; do
  W=$D/std_${name}_test1000.jsonl
  qa() {  # ckpt name [mem_dir] [extra]
    [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
    $PYT scripts/qa_eval.py --ckpt $1 --name $2 --data $W ${3:+--mem_dir $3} "${@:4}" 2>&1 | grep --line-buffered -v Warning | tail -1
  }
  ref() {  # ckpt [extra]
    [ -f $1/refined_k10/std_$name/meta.json ] || $PYT scripts/refine_dump.py --ckpt $1 --data $W --steps 10 --batch_size 16 \
      --shard_size 1008 --check 200 --out $1/refined_k10/std_$name "${@:2}" 2>&1 | grep --line-buffered -E "check|Error"
  }
  log "Llama $name"
  [ -f $M/closed_book/qa_eval/std_$name.summary.json ] || $PYT scripts/closed_book.py --backbone $B --data $W \
    --name std_$name 2>&1 | grep -v Warning | tail -1
  qa $M/uncompressed std_$name "" --uncompressed $B
  ref $R; ref $FB; ref $FD --original_generator
  qa $R std_$name; qa $R std_${name}_refk10 $R/refined_k10/std_$name
  for F in $FB $FC $FD; do
    qa $F std_$name
    mem=$F/refined_k10/std_$name; [ $F = $FC ] && mem=$R/refined_k10/std_$name
    qa $F std_${name}_refk10 $mem
  done
done
log done
