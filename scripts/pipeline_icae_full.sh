#!/bin/bash
# ICAE v2 full runs for the main table with the setting from the 200 Web QA tuning questions (lr 1e-2, K=20, snapshot
# at 10; results/icae/webqa200_lr*.summary.json): Web QA, Swap-Sub, NQ-Swap, Fresh and the Swap-Org control, each the
# gold passage among three distractors (4 passages, 512 tokens -> 128 slots). Raw text and closed-book included.
# Log: logs/pipeline_icae_full.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
for s in webqa swap nqswap fresh swaporg; do
  log "$s"
  [ -f results/icae/${s}_lr1e-2_k20.summary.json ] || $PYT scripts/icae_eval.py --set $s --steps 20 --snap 10 --lr 1e-2 \
    --batch_size 4 --check 50 --name ${s}_lr1e-2_k20 2>&1 | grep -v -i warn | grep -E "^[0-9]+/[0-9]+|Error|Traceback" | awk 'NR%25==0' | tail -3
done
log "icae full done"
