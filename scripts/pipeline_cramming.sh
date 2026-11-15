#!/bin/bash
# Optimization-only baseline (Kuratov et al. 2025 protocol, scripts/cramming.py) vs. the amortized start, on 200
# Wiki / Swap-Sub / Web QA passages: random start and compressor start, AdamW lr 1e-2, betas (0.9, 0.9), wd 0.01,
# up to 5,000 steps, early stop at token accuracy 1.0; then QA with the Frozen-Comp reader. Runs after
# scripts/pipeline_training_swap.sh. Progress: logs/pipeline_cramming.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400; FC=$M/qa_C_distill_from1400/final
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3734719 2>/dev/null; do sleep 60; done
for t in "qca_test200 $D/pisco_qca_test200.jsonl" "swap2_sub200 $D/qca_swap_v2_test200.jsonl" "webqa2n200 $D/webqa5v2_test200.jsonl"; do
  read name data <<< "$t"
  for init in embed compressor; do
    O=$R/cramming/${name}_$init
    log "cramming $name init=$init"
    [ -f $O/meta.json ] || $PY scripts/cramming.py --ckpt $R --data $data --init $init --batch_size 8 --out $O 2>&1       | grep --line-buffered -v -i -E "warn|Loading"
    [ -f $FC/qa_eval/${name}_cram_$init.summary.json ] || $PY scripts/qa_eval.py --ckpt $FC --name ${name}_cram_$init       --data $data --mem_dir $O 2>&1 | grep -v Warning | tail -1
  done
done
log "done"
