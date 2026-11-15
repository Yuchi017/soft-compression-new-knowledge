#!/bin/bash
# 2026-11-11: QA-targeted refinement after pipeline_gradalign_1111. Synthetic questions (qgen), then refinement with
# oracle / syn / kl / recon_kl objectives (PISCO-like, K=10, lr 1e-2) and QA on Swap-Sub, Web QA, Wiki.
# Restores and starts the held seed pipeline at the end. Log: logs/pipeline_refineqa_1111.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
Q=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final; D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3255472 2>/dev/null; do sleep 30; done
declare -A DATA=([swap2_sub]=$D/qca_swap_v2_test1000.jsonl [webqa2n1000]=$D/webqa5v2_test1000.jsonl [qca_test]=$D/pisco_qca_test1000.jsonl)
for s in swap2_sub webqa2n1000 qca_test; do
  log "oracle $s"
  $PY scripts/refine_qa.py --set $s --mode oracle 2>&1 | grep -E "wrote|done|Error"
  [ -f $Q/qa_eval/${s}_qa_oracle.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name ${s}_qa_oracle --data ${DATA[$s]} --mem_dir $Q/refined_k10_qa_oracle/$s 2>&1 | grep -v Warning | tail -1
done
for s in swap2_sub webqa2n1000 qca_test; do
  log "qgen $s"; $PY scripts/qgen.py --set $s 2>&1 | grep -E "wrote|exists|Error"
done
for m in kl syn recon_kl; do
  for s in swap2_sub webqa2n1000 qca_test; do
    log "$m $s"
    $PY scripts/refine_qa.py --set $s --mode $m 2>&1 | grep -E "wrote|done|Error"
    [ -f $Q/qa_eval/${s}_qa_$m.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name ${s}_qa_$m --data ${DATA[$s]} --mem_dir $Q/refined_k10_qa_$m/$s 2>&1 | grep -v Warning | tail -1
  done
done
log "refine_qa done; starting the held seed pipeline"
mv scripts/pipeline_seeds_v2.sh.hold scripts/pipeline_seeds_v2.sh
nohup bash scripts/pipeline_seeds_v2.sh >> logs/pipeline_seeds_v2.log 2>&1 &
