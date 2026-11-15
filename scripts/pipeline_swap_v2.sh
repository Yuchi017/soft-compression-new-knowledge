#!/bin/bash
# Swap v2 (data/processed/qca_swap_v2_test1000.jsonl, judge-filtered): swap2_sub = substituted passage (gold =
# sub_answers), swap2_org = original passage. Closed-book, uncompressed, zero-shot, and the three QA regimes on their
# own compressor's vectors, original and refined (K=10, original generator); reconstruction of the step-1400 vectors.
# Starts after scripts/pipeline_refine_controls.sh.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
S=data/processed/qca_swap_v2_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "^/bin/bash scripts/pipeline_refine_controls.sh" >/dev/null; do sleep 60; done
fld() { [ $1 = swap2_org ] && echo org_context || echo context; }
qa() {  # ckpt name [mem_dir] [extra]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $1 $2"; return; }
  local base=${2%_refk10}
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $S --field $(fld $base) ${3:+--mem_dir $3} "${@:4}" 2>&1 | grep -v Warning | tail -1
}
ref() {  # ckpt name [extra]
  [ -f $1/refined_k10/$2/meta.json ] || $PY scripts/refine_dump.py --ckpt $1 --data $S --field $(fld $2) --steps 10 \
    --batch_size 16 --shard_size 1008 --check 200 --out $1/refined_k10/$2 "${@:3}" 2>&1 | grep -E "check|Error"
}
for t in swap2_sub swap2_org; do
  log "$t: closed-book, uncompressed, reconstruction"
  [ -f $M/closed_book/qa_eval/$t.summary.json ] || $PY scripts/closed_book.py --data $S --name $t --field $(fld $t) 2>&1 | grep -v Warning | tail -1
  qa $M/uncompressed $t "" --uncompressed Qwen/Qwen3.5-4B
  [ -f $M/recon/step-1400/recon_eval/$t.summary.json ] || $PY scripts/recon_eval.py --ckpt $M/recon/step-1400 --data $S \
    --field $(fld $t) --name $t 2>&1 | grep "$t ("
  log "$t: refine"
  ref $M/recon/step-1400 $t
  ref $M/qa_B_distill_from1400/final $t
  ref $M/qa_D_distill_from1400/final $t --original_generator
  log "$t: QA"
  qa $M/recon/step-1400 $t
  qa $M/recon/step-1400 ${t}_refk10 $M/recon/step-1400/refined_k10/$t
  qa $M/qa_C_distill_from1400/final $t
  qa $M/qa_C_distill_from1400/final ${t}_refk10 $M/recon/step-1400/refined_k10/$t
  for c in qa_B_distill_from1400 qa_D_distill_from1400; do
    qa $M/$c/final $t
    qa $M/$c/final ${t}_refk10 $M/$c/final/refined_k10/$t
  done
done
log done
