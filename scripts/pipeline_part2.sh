#!/bin/bash
# Part 2 (published compressors, BERGEN protocol, 1,000 sampled questions per test set; ASQA all 948), after
# scripts/pipeline_cramming.sh. K and lr are chosen on Web QA, never on the test sets:
#  xRAG : K sweep on 200 Web QA questions (gold passage as top-1; lr 1e-2), best K by BERGEN match (ties -> smaller K),
#         then the five BERGEN sets (top-1)
#  PISCO: lr 1e-2, K=50 (its Web QA optimum), answers also at K=10 (--snap 10), top-5, max 128 new tokens
# Progress: logs/pipeline_part2.log
cd "$(dirname "$0")/.."
set -o pipefail  # the smoke-test branch below tests the python exit status
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}; PYC=${PY_PISCO:-python}
D=data/processed
SETS="kilt_nq kilt_triviaqa kilt_hotpotqa asqa popqa"
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3771154 2>/dev/null; do sleep 60; done  # after scripts/pipeline_std.sh

log "xRAG smoke test"
if $PYT scripts/xrag_eval.py --data $D/webqa5v2_test200.jsonl --n 8 --steps 2 --check 8 --name smoke      --out_dir results/xrag_smoke 2>&1 | grep -v -i warn | tail -3; then
  log "xRAG K sweep on Web QA 200"
  [ -f results/xrag_bergen/webqa200_sweep.summary.json ] || $PYT scripts/xrag_eval.py --data $D/webqa5v2_test200.jsonl     --steps 50 --snap 5,10,20,30 --name webqa200_sweep 2>&1 | grep --line-buffered -v -i warn | tail -12
  K=$(python3 -c "
import json;m=json.load(open('results/xrag_bergen/webqa200_sweep.summary.json'))['metrics']
c={k:m[f'xrag_ref_k{k}_bergen'] for k in (5,10,20,30)};c[50]=m['xrag_ref_bergen']
print(max(sorted(c),key=lambda k:(c[k],-k)))")
  log "xRAG: K=$K"
  for ds in $SETS; do
    [ -f results/xrag_bergen/${ds}_n1000_k$K.summary.json ] || $PYT scripts/xrag_eval.py --data $D/bergen_$ds.jsonl --n 1000       --steps $K --name ${ds}_n1000_k$K 2>&1 | grep --line-buffered -v -i warn | tail -12
  done
else
  log "xRAG smoke test failed, skipping xRAG"
fi

log "PISCO"
for ds in $SETS; do
  [ -f results/pisco_bergen/${ds}_n1000_k50.summary.json ] || $PYC scripts/pisco_webqa5.py --data $D/bergen_$ds.jsonl --n 1000     --steps 50 --snap 10 --lr 1e-2 --max_new_tokens 128 --batch_size 4 --check 100 --out_dir results/pisco_bergen     --name ${ds}_n1000_k50 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -12
done
log "done"
