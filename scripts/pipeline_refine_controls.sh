#!/bin/bash
# (a') the pisco_like+recon QA reader rewrites its vectors refined with the ORIGINAL generator: are the original
# generator's corrections readable by a reader whose compressor/decoder moved away from it?
# Controls on my_own (step-1400 vectors, reader qa_C_distill) and pisco_like (reader qa_D_distill):
# random direction with the refinement's move size; refinement towards the wrong passage. qca_test.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
T=data/processed/pisco_qca_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3551377 2>/dev/null; do sleep 60; done
log "(a') pisco_like+recon reader rewrites vectors refined with the original generator"
F=$M/qa_D_distill_recon1_from1400/final
$PY scripts/recon_eval.py --ckpt $F --data $T --name qca_test_qagen_refk10 --mem_dir $F/refined_k10/qca_test 2>&1 | grep "qagen_refk10 ("
for t in "my_own $M/recon/step-1400 $M/qa_C_distill_from1400/final $M/recon/step-1400/refined_k10/qca_test" \
         "pisco_like $M/qa_D_distill_from1400/final $M/qa_D_distill_from1400/final $M/qa_D_distill_from1400/final/refined_k10/qca_test"; do
  set -- $t
  log "controls, $1"
  for mode in random wrong; do
    O=$3/refined_ctrl_$mode/qca_test
    [ -f $O/meta.json ] || $PY scripts/refine_controls.py --mode $mode --ckpt $2 --data $T --ref_dir $4 --original_generator \
      --out $O 2>&1 | grep -E "stored|Error"
    $PY scripts/qa_eval.py --ckpt $3 --name qca_test_ctrl_$mode --data $T --mem_dir $O 2>&1 | grep -v Warning | tail -1
  done
done
log done
