#!/bin/bash
# xRAG refinement with an lr that matches the scale of its token (scripts/xrag_diag.py: projected token norm ~13,000
# vs 0.17 for Mistral token embeddings, so lr 1e-2 moved it by 0.2% in 50 steps). Inserted between PISCO's TriviaQA
# and HotpotQA runs: when the TriviaQA summary appears, stop pipeline_part2.sh, sweep lr x K on Web QA 200, run the
# five BERGEN sets with the best (lr, K), then restart pipeline_part2.sh (skips finished outputs -> PISCO HotpotQA).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
while [ ! -f results/pisco_bergen/kilt_triviaqa_n1000_k50.summary.json ]; do sleep 30; done
log "PISCO TriviaQA done; stopping Part 2"
kill 176205 397615 2>/dev/null
sleep 2
for p in $(ps -eo pid,args | awk '$3=="scripts/pisco_webqa5.py" {print $1}'); do kill $p; done
while ps -eo args | awk '$2=="scripts/pisco_webqa5.py"' | grep -q .; do sleep 5; done
sleep 10
for lr in 1 3 10; do
  log "xRAG sweep lr $lr"
  [ -f results/xrag_bergen/webqa200_sweep_lr$lr.summary.json ] || $PYT scripts/xrag_eval.py --data $D/webqa5v2_test200.jsonl \
    --steps 50 --snap 10,20 --lr $lr --no_text --name webqa200_sweep_lr$lr 2>&1 | grep --line-buffered -v -i warn | tail -14
done
read LR K < <(python3 -c "
import json
c={}
for lr in ('1','3','10'):
    m=json.load(open(f'results/xrag_bergen/webqa200_sweep_lr{lr}.summary.json'))['metrics']
    for k in (10,20): c[(lr,k)]=m[f'xrag_ref_k{k}_bergen']
    c[(lr,50)]=m['xrag_ref_bergen']
print(*max(sorted(c,key=lambda x:(float(x[0]),x[1])),key=lambda x:c[x]))")  # ties -> smaller lr, then smaller K
log "xRAG: lr $LR K $K"
for ds in kilt_nq kilt_triviaqa kilt_hotpotqa asqa popqa; do
  [ -f results/xrag_bergen/${ds}_n1000_lr${LR}_k$K.summary.json ] || $PYT scripts/xrag_eval.py --data $D/bergen_$ds.jsonl \
    --n 1000 --steps $K --lr $LR --no_text --name ${ds}_n1000_lr${LR}_k$K 2>&1 | grep --line-buffered -v -i warn | tail -14
done
log "restart Part 2"
bash scripts/pipeline_part2.sh > logs/pipeline_part2_resume2.log 2>&1
log "done"
