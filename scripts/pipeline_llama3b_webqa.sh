#!/bin/bash
# Web QA v2 (1,000 questions, gold passage only) for Llama-3.2-3B-Instruct, as for Qwen in
# scripts/pipeline_paper_queue2.sh (part A): uncompressed, closed-book, zero-shot (recon ckpt) and the three regimes,
# each with and without refinement (K=10, original generator, own compressor start; Frozen-Comp reads the
# recon checkpoint's refined vectors). Progress: logs/pipeline_llama3b_webqa.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
B=unsloth/Llama-3.2-3B-Instruct
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
R=$M/recon/step-1400
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
W=data/processed/webqa5v2_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # ckpt name [mem_dir] [extra args...]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $W ${3:+--mem_dir $3} "${@:4}" 2>&1 | grep --line-buffered -v Warning | tail -1
}
ref() {  # ckpt [extra args]
  [ -f $1/refined_k10/webqa2n1000/meta.json ] || $PY scripts/refine_dump.py --ckpt $1 --data $W --steps 10 --batch_size 16 \
    --shard_size 1008 --check 200 --out $1/refined_k10/webqa2n1000 "${@:2}" 2>&1 | grep --line-buffered -E "check|Error"
}
log "closed-book / uncompressed"
[ -f $M/closed_book/qa_eval/webqa2n1000.summary.json ] || $PY scripts/closed_book.py --backbone $B --data $W \
  --name webqa2n1000 2>&1 | grep -v Warning | tail -1
qa $M/uncompressed webqa2n1000 "" --uncompressed $B
log "refine"
ref $R
ref $FB
ref $FD --original_generator
log "QA"
qa $R webqa2n1000; qa $R webqa2n1000_refk10 $R/refined_k10/webqa2n1000
for F in $FB $FC $FD; do
  qa $F webqa2n1000
  mem=$F/refined_k10/webqa2n1000; [ $F = $FC ] && mem=$R/refined_k10/webqa2n1000
  qa $F webqa2n1000_refk10 $mem
done
log "done"
