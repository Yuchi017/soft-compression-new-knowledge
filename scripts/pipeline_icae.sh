#!/bin/bash
# ICAE v2 (fine-tuned, Mistral-7B) with refinement: pilot (8 questions), then lr sweep on the 200 Web QA tuning
# questions (the set used for PISCO / xRAG; lr in {1e-2, 1e-1, 1}, K = 10 / 20 / 50). Full runs follow once lr / K
# are chosen. Log: logs/pipeline_icae.log (run as a step of scripts/pipeline_pisco_entity.sh)
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
log pilot
$PYT scripts/icae_eval.py --set webqa --n 8 --steps 5 --batch_size 4 --check 4 --name pilot_webqa8 2>&1 | grep -v -i warn | tail -25
[ -f results/icae/pilot_webqa8.summary.json ] || { log "pilot failed, skip ICAE"; exit 0; }
for lr in 1e-2 1e-1 1; do
  log "sweep lr $lr"
  extra=--no_text; [ $lr = 1e-2 ] && extra=""
  [ -f results/icae/webqa200_lr$lr.summary.json ] || $PYT scripts/icae_eval.py --set webqa --ids_from data/processed/webqa5v2_test200.jsonl \
    --steps 50 --snap 10,20 --lr $lr --check 20 $extra --name webqa200_lr$lr 2>&1 | grep -v -i warn | tail -14
done
log "icae sweep done"
