#!/bin/bash
# Best of N random moves (suggested control): for each passage, 10 random moves of the same size as refinement
# (scripts/refine_controls.py --mode random, seeds 0-9, sizes from the K=10 refined store), PISCO-like 45k model,
# Wiki / Swap-Sub / Web QA. Per move: QA (qa_eval --mem_dir) and the reconstruction loss under the original generator
# (scripts/store_recon_loss.py, also for the refined and the unrefined vectors). Analysis: scripts/random_bestof.py
# (best move chosen by reconstruction loss = label-free; by QA = oracle upper bound).
# Run from scripts/pipeline_lr_sweep.sh. Log: logs/pipeline_random_bestof.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; C=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final; O=$C/random_bestof
for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl"; do
  set -- $t; n=$1; W=$2
  $PYT scripts/store_recon_loss.py --ckpt $C --data $W --mem_dir $C/refined_k10/$n --out $O/loss_${n}_refk10.json 2>&1 | grep -v -i -E "warn|Loading" | tail -1
  for s in 0 1 2 3 4 5 6 7 8 9; do
    st=$O/stores/${n}_s$s
    [ -f $st/meta.json ] || $PYT scripts/refine_controls.py --mode random --ckpt $C --data $W --ref_dir $C/refined_k10/$n \
      --seed $s --out $st 2>&1 | grep -v -i -E "warn|Loading" | tail -1
    [ -f $C/qa_eval/${n}_rand$s.summary.json ] || $PYT scripts/qa_eval.py --ckpt $C --name ${n}_rand$s --data $W --mem_dir $st \
      2>&1 | grep -v Warning | tail -1
    $PYT scripts/store_recon_loss.py --ckpt $C --data $W --mem_dir $st --out $O/loss_${n}_s$s.json 2>&1 | grep -v -i -E "warn|Loading" | tail -1
  done
done
echo "[$(date '+%F %T')] random best-of done"
