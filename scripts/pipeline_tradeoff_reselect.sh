#!/bin/bash
# 2026-11-12: lr re-selection for the trade-off on BOTH dev sets (mean of Swap val 200 and Web QA tuning 200), the
# same rule for 4 / 8 / 24 vectors; then the test sets for every (model, K) whose choice changes.
# Log: logs/pipeline_tradeoff_reselect.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; D=data/processed; DEV=$D/qca_swap_val200.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3519822 2>/dev/null; do sleep 30; done
refine_eval() {  # model data K lr outdir evalname
  local Q=$M/$1/final
  [ -f $5/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q --data $2 --steps $3 --lr $4 --batch_size 16 \
      --shard_size 1008 --check 0 --original_generator --out $5 2>&1 | grep --line-buffered -E "Error|Traceback"
  [ -f $Q/qa_eval/$6.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name $6 --data $2 --mem_dir $5 2>&1 \
      | grep -v Warning | tail -1
}
for m in qa_D_distill_mem4_from1400 qa_D_distill_from1400 qa_D_distill_mem24_from1400; do
  Q=$M/$m/final
  [ -f $Q/qa_eval/swapval200.summary.json ] || $PY scripts/qa_eval.py --ckpt $Q --name swapval200 --data $DEV 2>&1 | grep -v Warning | tail -1
  for lr in 1e-2 3e-2 1e-1; do for K in 10 30 50; do
    log "dev swap $m lr=$lr K=$K"
    refine_eval $m $DEV $K $lr $Q/refined_lrsweep/swapval200_lr${lr}_k$K swapval200_lr${lr}_k$K
  done; done
done
log "selecting lr on both dev sets"
$PY - > results/tradeoff_lr_choice_bothdev.txt <<'PYEOF'
import json, os
M = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
g = lambda m, n: json.load(open(f"{M}/{m}/final/qa_eval/{n}.summary.json"))["metrics"]["match"]["mean"]
for m in ["qa_D_distill_mem4_from1400", "qa_D_distill_from1400", "qa_D_distill_mem24_from1400"]:
    for K in (10, 30, 50):
        best = None
        for lr in ("1e-2", "3e-2", "1e-1"):
            v = (g(m, f"swapval200_lr{lr}_k{K}") + g(m, f"webqa200_lr{lr}_k{K}")) / 2
            if best is None or v > best[1] + 1e-9:
                best = (lr, v)
        print(m, K, best[0], round(best[1], 4))
PYEOF
cat results/tradeoff_lr_choice_bothdev.txt
declare -A DATA=([swap2_sub]=$D/qca_swap_v2_test1000.jsonl [webqa2n1000]=$D/webqa5v2_test1000.jsonl [qca_test]=$D/pisco_qca_test1000.jsonl)
for KK in 10 50 30; do
awk -v k=$KK '$2==k' results/tradeoff_lr_choice_bothdev.txt | while read m K lr v; do
  for s in swap2_sub webqa2n1000 qca_test; do
    Q=$M/$m/final
    if [ $K = 10 ] && [ $lr = 1e-2 ]; then continue; fi
    if [ -f $Q/qa_eval/${s}_refk${K}_lr$lr.summary.json ]; then continue; fi
    log "test $m K=$K lr=$lr $s"
    refine_eval $m ${DATA[$s]} $K $lr $Q/refined_k${K}_lr$lr/$s ${s}_refk${K}_lr$lr
  done
done
done
log "reselect done"
