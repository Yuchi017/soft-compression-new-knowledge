#!/bin/bash
# Lost vs. restored content per masked-loss refinement (scripts/masked_recon_check.py), Frozen-Comp (step-1400 start)
# and Joint (own start), Wiki and Swap-Sub, first 200 passages. Runs after scripts/pipeline_webqa_ksweep.sh.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3482861 2>/dev/null; do sleep 60; done

for t in "C $M/recon/step-1400" "D $M/qa_D_distill_from1400/final"; do
  read tag ck <<< "$t"
  for u in "qca_test $D/pisco_qca_test1000.jsonl answers" "swap2_sub $D/qca_swap_v2_test1000.jsonl sub_answers"; do
    read name data ans <<< "$u"
    out=results/masked_recon/${tag}_${name}.json
    log "$tag $name"
    [ -f $out ] || $PY scripts/masked_recon_check.py --ckpt $ck --data $data --answers $ans --out $out --mem \
      full=$ck/refined_k10/$name entity=$ck/refined_k10_entity/$name nonentity=$ck/refined_k10_nonentity/$name \
      random=$ck/refined_k10_random/$name 2>&1 | grep --line-buffered -v -E "^[0-9]+/|Warning"
  done
done
log done
