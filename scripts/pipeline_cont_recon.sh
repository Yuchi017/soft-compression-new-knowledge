#!/bin/bash
# Baseline for refinement: adapt the compressor itself (amortized) with the same unlabeled reconstruction loss,
# then compress as usual. Frozen-Comp setting: start = recon/step-1400 (refinement's start), original generator,
# Frozen-Comp reader (qa_C_distill_from1400) reads the new vectors.
#   ffw   : continue on 20,100 FineFineWeb train passages (in domain for Web QA, documents disjoint from its test), 1 epoch
#   tweb  : transductive, on the 1,000 Web QA test passages themselves, 10 epochs (= the passage-passes of K=10)
#   tswap : transductive, on the 1,000 Swap-Sub test passages, 10 epochs
# Each: QA from the adapted compressor, and with K=10 refinement on top; Wiki to check forgetting.
# Progress: logs/pipeline_cont_recon.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400
FC=$M/qa_C_distill_from1400/final
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }

for v in "ffw $D/finefineweb_train.jsonl 1" "tweb $D/webqa5v2_test1000.jsonl 10" "tswap $D/qca_swap_v2_test1000.jsonl 10"; do
  read tag data ep <<< "$v"
  C=$M/recon_cont_$tag
  log "train $C"
  [ -d $C/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage recon --init $R --train $data --epochs $ep \
    --n_val 32 --eval_steps 100000 --out $C > logs/Qwen3.5-4B_Qwen3.5-4B_recon_cont_$tag.log 2>&1
  [ -d $C/final ] || { log "training $tag failed"; continue; }
  tail -c 300 logs/Qwen3.5-4B_Qwen3.5-4B_recon_cont_$tag.log | tr '\r' '\n' | tail -2
  tests="webqa2n1000:$D/webqa5v2_test1000.jsonl qca_test:$D/pisco_qca_test1000.jsonl"
  [ $tag = tswap ] && tests="swap2_sub:$D/qca_swap_v2_test1000.jsonl qca_test:$D/pisco_qca_test1000.jsonl"
  for t in $tests; do
    name=${t%%:*}; tdata=${t#*:}
    for K in 0 10; do
      out=$C/final/refined_k$K/$name
      [ -f $out/meta.json ] || $PY scripts/refine_dump.py --ckpt $C/final --data $tdata --steps $K --batch_size 16 \
        --shard_size 1008 --check 200 --out $out 2>&1 | grep --line-buffered -E "check|Error"
      v2=${name}_cont${tag}; [ $K = 10 ] && v2=${v2}_refk10
      [ -f $FC/qa_eval/$v2.summary.json ] || $PY scripts/qa_eval.py --ckpt $FC --name $v2 --data $tdata --mem_dir $out \
        2>&1 | grep --line-buffered -v Warning | tail -1
    done
  done
done
log done
