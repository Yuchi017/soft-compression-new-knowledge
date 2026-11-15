#!/bin/bash
# 2026-11-11: accuracy-cost trade-off (v2: lr chosen on dev, as for every other system). Waits for pipeline_seeds_v2,
# then (1) cost timing, (2) dev sweep on the 200 Web QA tuning questions (webqa5v2_test200), lr {1e-2,3e-2,1e-1} x
# K {10,30,50}, for the PISCO-like models with 4 / 8 / 24 vectors (original generator), (3) per (model, K) the dev-best
# lr (ties -> smaller lr) on Swap-Sub, Web QA, Wiki. Log: logs/pipeline_tradeoff_1111.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed; DEV=$D/webqa5v2_test200.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
until grep -q "seeds done" logs/pipeline_seeds_v2.log; do sleep 60; done
while pgrep -f "scripts/pipeline_seeds_v2.sh" >/dev/null; do sleep 30; done
log "cost timing"
[ -f results/cost_tradeoff.json ] || $PY scripts/cost_tradeoff.py 2>&1 | grep -v -E "Warning|Fetching|Loading"
MODELS="qa_D_distill_mem4_from1400 qa_D_distill_from1400 qa_D_distill_mem24_from1400"
refine_eval() {  # model data K lr outdir evalname
  local Q=$M/$1/final
  [ -f $6.meta ] || true
  [ -f $5/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $2 --steps $3 --lr $4 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $5 2>&1 | grep --line-buffered -E "Error|Traceback"
  [ -f $Q/qa_eval/$6.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name $6 --data $2 --mem_dir $5 2>&1 \
      | grep -v Warning | tail -1
}
for m in $MODELS; do
  Q=$M/$m/final
  [ -f $Q/qa_eval/webqa200.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name webqa200 --data $DEV 2>&1 | grep -v Warning | tail -1
  for lr in 1e-2 3e-2 1e-1; do for K in 10 30 50; do
    log "dev $m lr=$lr K=$K"
    refine_eval $m $DEV $K $lr $Q/refined_lrsweep/webqa200_lr${lr}_k$K webqa200_lr${lr}_k$K
  done; done
done
log "selecting lr"
$PY - > results/tradeoff_lr_choice.txt <<'PYEOF'
import json, os
M = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
for m in ["qa_D_distill_mem4_from1400", "qa_D_distill_from1400", "qa_D_distill_mem24_from1400"]:
    for K in (10, 30, 50):
        best = None
        for lr in ("1e-2", "3e-2", "1e-1"):
            p = f"{M}/{m}/final/qa_eval/webqa200_lr{lr}_k{K}.summary.json"
            if os.path.exists(p):
                v = json.load(open(p))["metrics"]["match"]["mean"]
                if best is None or v > best[1] + 1e-9:
                    best = (lr, v)
        print(m, K, best[0], best[1])
PYEOF
cat results/tradeoff_lr_choice.txt
declare -A DATA=([swap2_sub]=$D/qca_swap_v2_test1000.jsonl [webqa2n1000]=$D/webqa5v2_test1000.jsonl [qca_test]=$D/pisco_qca_test1000.jsonl)
for KK in 10 50 30; do   # K=10 and K=50 first for every model, K=30 last
awk -v k=$KK '$2==k' results/tradeoff_lr_choice.txt | while read m K lr v; do
  for s in swap2_sub webqa2n1000 qca_test; do
    Q=$M/$m/final
    if [ $K = 10 ] && [ $lr = 1e-2 ]; then continue; fi   # existing main-recipe results (refined_k10, *_refk10)
    log "test $m K=$K lr=$lr $s"
    refine_eval $m ${DATA[$s]} $K $lr $Q/refined_k${K}_lr$lr/$s ${s}_refk${K}_lr$lr
  done
done
done
log "tradeoff done"
