#!/bin/bash
# 2026-11-12: NQ-Org, the control paired with NQ-Swap (same 1,000 decontaminated NQ-Swap questions, original passage,
# gold = original answer), as Swap-Org is to Swap-Sub. Every system of tab:main2 with its recipe:
# PISCO (lr 3e-2, K=10; raw + closed-book from the same script), xRAG (lr 3, K=20), Qwen / Llama raw, closed-book,
# ICAE-like (B) and PISCO-like (D, original generator), K=10. Runs after the top-5 training (same GPU, serial).
# Started as scripts/pipeline_top5_ours.sh.nqorg so the grid's requeue keeps waiting. Log: logs/pipeline_nqorg.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYC=${PY_PISCO:-python}; PYT=${PY_TRAIN:-python}
D=data/processed; W=$D/std_nqswap_test1000.jsonl; F="--field org_context"
log() { echo "[$(date '+%F %T')] $*"; }
while pgrep -f "^bash scripts/pipeline_top5_ours.sh$" >/dev/null; do sleep 30; done
log "PISCO"
[ -f results/pisco_gold/nqorg_lr3e-2_k10.summary.json ] || $PYC scripts/pisco_webqa5.py --data $D/pisco_gold_nqorg.jsonl \
  --steps 10 --snap 5 --lr 3e-2 --batch_size 16 --check 0 --out_dir results/pisco_gold --name nqorg_lr3e-2_k10 2>&1 \
  | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters" | tail -6
log "xRAG"
[ -f results/xrag_gold/nqorg_lr3_k20.summary.json ] || $PYT scripts/xrag_eval.py --data $D/pisco_gold_nqorg.jsonl \
  --steps 20 --lr 3 --out_dir results/xrag_gold --name nqorg_lr3_k20 2>&1 | grep --line-buffered -v -i warn | tail -6
for spec in "ckpt/Qwen3.5-4B_Qwen3.5-4B Qwen/Qwen3.5-4B" "ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct unsloth/Llama-3.2-3B-Instruct"; do
  read M B <<< "$spec"
  log "$M raw / closed-book"
  [ -f $M/uncompressed/qa_eval/std_nqorg.summary.json ] || $PYT scripts/qa_eval.py --ckpt $M/uncompressed --uncompressed $B --name std_nqorg --data $W $F 2>&1 | grep -v Warning | tail -1
  [ -f $M/closed_book/qa_eval/std_nqorg.summary.json ] || $PYT scripts/closed_book.py --backbone $B --data $W $F --name std_nqorg 2>&1 | grep -v Warning | tail -1
  for S in B D; do
    C=$M/qa_${S}_distill_from1400/final; ext=""; [ $S = D ] && ext=--original_generator
    log "$C"
    [ -f $C/qa_eval/std_nqorg.summary.json ] || $PYT scripts/qa_eval.py --ckpt $C --name std_nqorg --data $W $F 2>&1 | grep -v Warning | tail -1
    [ -f $C/refined_k10/std_nqorg/meta.json ] || $PYT scripts/refine_dump.py --ckpt $C --data $W $F --steps 10 --batch_size 16 \
      --shard_size 1008 --check 0 $ext --out $C/refined_k10/std_nqorg 2>&1 | grep -E "Error|Traceback"
    [ -f $C/qa_eval/std_nqorg_refk10.summary.json ] || $PYT scripts/qa_eval.py --ckpt $C --name std_nqorg_refk10 --data $W $F \
      --mem_dir $C/refined_k10/std_nqorg 2>&1 | grep -v Warning | tail -1
  done
done
log "nqorg done"
