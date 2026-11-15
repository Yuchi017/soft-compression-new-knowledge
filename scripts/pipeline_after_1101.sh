#!/bin/bash
# After scripts/pipeline_fill_1101.sh: (1) cost timing for sec:cost; (2) Qwen K=50 refinement (as PISCO) on Swap-Sub
# and Web QA v2 for the three regimes, for the gain-vs-gap figure (same start / generator / lr as K=10).
# Progress: logs/pipeline_after_1101.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3366605 2>/dev/null; do sleep 60; done  # after scripts/pipeline_fill_1101.sh

log "cost timing"
[ -f results/cost_timing.json ] || $PY scripts/cost_timing.py 2>&1 | grep -v -i warn | tail -12

for t in "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
  read name data <<< "$t"
  log "K=50 $name"
  for C in "$R" "$FB" "$FD --original_generator"; do
    read ck extra <<< "$C"
    [ -f $ck/refined_k50/$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $ck --data $data --steps 50 --batch_size 16 \
      --shard_size 1008 --check 200 $extra --out $ck/refined_k50/$name 2>&1 | grep --line-buffered -E "check|Error"
  done
  for F in $FB $FC $FD; do
    [ -f $F/qa_eval/${name}_refk50.summary.json ] && continue
    mem=$F/refined_k50/$name; [ $F = $FC ] && mem=$R/refined_k50/$name
    $PY scripts/qa_eval.py --ckpt $F --name ${name}_refk50 --data $data --mem_dir $mem 2>&1 | grep --line-buffered -v Warning | tail -1
  done
done
log done
