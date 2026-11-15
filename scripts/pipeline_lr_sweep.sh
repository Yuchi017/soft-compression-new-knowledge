#!/bin/bash
# Larger lr, fewer steps? Qwen Frozen-Gen and Joint, refinement lr {1e-2, 3e-2, 1e-1} x K {5, 10, 20}, on dev data
# only: 200 Swap val items (data/processed/qca_swap_val200.jsonl, val split) and the 200 Web QA tuning questions
# (webqa5v2_test200, already disclosed as used for tuning). Same recipe as refine_dump otherwise.
# Log: logs/pipeline_lr_sweep.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
# (run as a step of scripts/pipeline_newdata_train.sh)
bash scripts/pipeline_branch700.sh >> logs/pipeline_branch700.log 2>&1
bash scripts/pipeline_reader_margin.sh >> logs/pipeline_reader_margin.log 2>&1
bash scripts/pipeline_swaporg_published.sh >> logs/pipeline_swaporg_published.log 2>&1
bash scripts/pipeline_random_bestof.sh >> logs/pipeline_random_bestof.log 2>&1
bash scripts/pipeline_scale_extra.sh scripts/scale_rows/pisco_mix.txt >> logs/pipeline_scale_extra.log 2>&1
bash scripts/pipeline_wiki_more.sh >> logs/pipeline_wiki_more.log 2>&1
bash scripts/pipeline_scale_extra.sh scripts/scale_rows/icae.txt >> logs/pipeline_scale_extra_icae.log 2>&1
M=ckpt/Qwen3.5-4B_Qwen3.5-4B; FB=$M/qa_B_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
for t in "swapval200 data/processed/qca_swap_val200.jsonl" "webqa200 data/processed/webqa5v2_test200.jsonl"; do
  set -- $t; name=$1; W=$2
  for X in $FB $FD; do
    extra=""; [ $X = $FD ] && extra=--original_generator
    [ -f $X/qa_eval/$name.summary.json ] || $PYT scripts/qa_eval.py --ckpt $X --name $name --data $W 2>&1 | grep -v Warning | tail -1
    for lr in 1e-2 3e-2 1e-1; do for K in 5 10 20; do
      tag=${name}_lr${lr}_k$K; out=$X/refined_lrsweep/$tag
      [ -f $out/meta.json ] || $PYT scripts/refine_dump.py --ckpt $X --data $W --steps $K --lr $lr --batch_size 16 \
        --shard_size 208 --check 0 --out $out $extra 2>&1 | grep --line-buffered -E "Error"
      [ -f $X/qa_eval/$tag.summary.json ] || { echo -n "$X "; $PYT scripts/qa_eval.py --ckpt $X --name $tag --data $W \
        --mem_dir $out 2>&1 | grep -v Warning | tail -1; }
    done; done
  done
done
log done
