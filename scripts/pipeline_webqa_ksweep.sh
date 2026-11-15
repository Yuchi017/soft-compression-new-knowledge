#!/bin/bash
# K curve on Web QA v2 (gold passage), first 200 of the PISCO 1,000 questions: Frozen-Gen, Frozen-Comp, Joint, each
# with its own compressor start, refinement through the original generator, the reader answering at every K
# (scripts/ksweep_online.py), plus QA token F1 and the original generator's rewrite of the first 100 passages (token F1,
# answer kept) at K in 0,1,3,5,10,20,30,50,100. Runs after scripts/pipeline_paper_queue2.sh.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3053129 2>/dev/null; do sleep 60; done

for F in $M/qa_D_distill_from1400/final $M/qa_C_distill_from1400/final $M/qa_B_distill_from1400/final; do
  log "K sweep webqa2n200 $F"
  [ -f $F/ksweep/webqa2n200.summary.json ] || $PY scripts/ksweep_online.py --ckpt $F --data data/processed/webqa5v2_test200.jsonl \
    --name webqa2n200 --check 100 2>&1 | grep --line-buffered -E "^[0-9]+/|Error|Traceback"
  # untested rewrite path (GPU busy when added): fall back to the plain K sweep if it crashed
  [ -f $F/ksweep/webqa2n200.summary.json ] || $PY scripts/ksweep_online.py --ckpt $F --data data/processed/webqa5v2_test200.jsonl \
    --name webqa2n200 2>&1 | grep --line-buffered -E "^[0-9]+/|Error|Traceback"
done
log done
