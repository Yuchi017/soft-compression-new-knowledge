#!/bin/bash
# Seed replication v2 (scripts/pipeline_seeds.sh failed: --seed also resampled the 44,800 training rows, most without
# distillation targets). Training rows fixed with --data_seed 0 (the seed-0 rows); --seed 1 / 2 vary init and data
# order only. Retrain the three Qwen regimes (Recon-Comp C, ICAE-like B, PISCO-like D) from recon/step-1400, same data,
# steps and distillation targets as qa_{B,C,D}_distill_from1400 (seed 0), then QA with and without refinement
# (K=10, lr 1e-2, original generator) on Wiki, Swap-Sub, Web QA and Fresh. C's compressor is frozen, so its
# refined vectors are recon/step-1400/refined_k10. Log: logs/pipeline_seeds_v2.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; R=$M/recon/step-1400; D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
for seed in 1 2; do
for S in B D C; do
  Q=$M/qa_${S}_distill_from1400_seed$seed
  log "train $Q"
  [ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup $S --init $R --n_train 44800 \
    --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --seed $seed --data_seed 0 --out $Q \
    > logs/Qwen3.5-4B_Qwen3.5-4B_qa_${S}_distill_from1400_seed$seed.log 2>&1
  [ -d $Q/final ] || { log "training $S seed $seed failed"; continue; }
  for t in "qca_test $D/pisco_qca_test1000.jsonl" "swap2_sub $D/qca_swap_v2_test1000.jsonl" "webqa2n1000 $D/webqa5v2_test1000.jsonl" \
           "fresh1000 $D/fresh_test1000.jsonl"; do
    read name data <<< "$t"
    log "$S seed $seed $name"
    if [ $S = C ]; then mem=$R/refined_k10/$name; else
      mem=$Q/final/refined_k10/$name
      [ -f $mem/meta.json ] || $PY scripts/refine_dump.py --ckpt $Q/final --data $data --steps 10 --batch_size 16 \
        --shard_size 1008 --check 0 --original_generator --out $mem 2>&1 | grep --line-buffered -E "Error"
    fi
    for v in "$name" "${name}_refk10"; do
      [ -f $Q/final/qa_eval/$v.summary.json ] && continue
      m=""; [ $v != $name ] && m="--mem_dir $mem"
      $PY scripts/qa_eval.py --ckpt $Q/final --name $v --data $data $m 2>&1 | grep --line-buffered -v Warning | tail -1
    done
  done
done
done
log "seeds done"
