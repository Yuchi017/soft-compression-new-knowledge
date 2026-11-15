#!/bin/bash
# 2026-11-11 anisotropy study, part 2: E2 entity probes, then E4-a (refinement restricted to the compressor's
# top-256 passage subspace / its complement / a random 256-dim subspace; PISCO-like, K=10, lr 1e-2, original generator)
# with QA on Wiki, Swap-Sub, Web QA. pipeline_seeds_v2.sh was stopped for this and is restarted at the end
# (it resumes: finished trainings, refine shards and eval summaries are skipped). Log: logs/pipeline_geometry_1111.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
Q=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final; D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }

log "E2 probes"
[ -f results/vec_probe/report.json ] || $PY scripts/vec_probe.py --n_train 4000 --out results/vec_probe 2>&1 | grep -v -E "Warning|Fetching"
for mode in out in rand; do
  for t in "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl" "qca_test $D/pisco_qca_test1000.jsonl"; do
    read name data <<< "$t"
    mem=$Q/refined_k10_sub_${mode}256/$name
    log "E4a $mode $name"
    $PY scripts/refine_subspace.py --mode $mode --k 256 --data $data --out $mem 2>&1 | grep -E "basis|Error|done"
    [ -f $Q/qa_eval/${name}_sub_${mode}256.summary.json ] || \
      $PY scripts/qa_eval.py --ckpt $Q --name ${name}_sub_${mode}256 --data $data --mem_dir $mem 2>&1 | grep -v Warning | tail -1
  done
done
log "geometry done; restarting pipeline_seeds_v2"
nohup bash scripts/pipeline_seeds_v2.sh >> logs/pipeline_seeds_v2.log 2>&1 &
