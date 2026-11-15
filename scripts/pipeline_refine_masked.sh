#!/bin/bash
# Which tokens of the reconstruction loss carry the QA gain? Refinement of the step-1400 vectors (original generator,
# K=10, lr 1e-2) with the loss on entity tokens only, non-entity tokens only, or a random token budget equal to the
# entity tokens; read by the Frozen-Comp reader on Wiki and Swap-Sub (full-loss refinement: .715 / .287).
# Started by scripts/run_chain3.sh.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400
FC=$M/qa_C_distill_from1400/final
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }

# K curve first (Frozen-Comp, single passage, first 200 test items): refine the step-1400 vectors up to K=100 with
# snapshots, then the Frozen-Comp reader answers from each snapshot (K=0 = no refinement).
for t in "qca_test200 $D/pisco_qca_test200.jsonl answers" "swap2_sub200 $D/qca_swap_v2_test200.jsonl sub_answers"; do
  read name data ans <<< "$t"
  O=$R/ksweep/$name
  log "K sweep $name"
  [ -f $O/curve.json ] || $PY scripts/refine_ksweep.py --ckpt $R --data $data --answers $ans --out $O 2>&1 | grep --line-buffered -E "K=|seconds|Error"
  for k in 0 1 3 5 10 20 30 50 100; do
    [ -f $FC/qa_eval/${name}_k$k.summary.json ] || $PY scripts/qa_eval.py --ckpt $FC --name ${name}_k$k --data $data \
      --mem_dir $O/k$k 2>&1 | grep --line-buffered -v Warning | tail -1
  done
done
# (PISCO lr 3e-2 K sweep stopped at 80/200 by the user: logs/pipeline_refine_masked_part1.log)
for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl"; do
  read name data <<< "$t"
  for part in entity nonentity random; do
    O=$R/refined_k10_$part/$name
    log "$name $part"
    [ -f $O/meta.json ] || $PY scripts/refine_masked.py --ckpt $R --data $data --part $part --out $O 2>&1 | grep -E "stored|Error"
    [ -f $FC/qa_eval/${name}_refk10_$part.summary.json ] || $PY scripts/qa_eval.py --ckpt $FC --name ${name}_refk10_$part \
      --data $data --mem_dir $O 2>&1 | grep --line-buffered -v Warning | tail -1
  done
done
log done
