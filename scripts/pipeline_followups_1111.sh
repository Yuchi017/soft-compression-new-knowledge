#!/bin/bash
# Reader-confidence (scripts/refine_confidence.py) and reconstruction-reader link (scripts/recon_reader_link.py) for
# more readers, after scripts/pipeline_recon_reader_link.sh (pid 2806289): Qwen ICAE-like, Llama-3.2-3B (all three
# regimes), Qwen 24-vector Recon-Comp. Readers whose start vectors the original generator can rewrite (Recon-Comp,
# ICAE-like) also get the start reconstruction (recon_eval, answer_kept) for the distortion / readout split.
# Forward passes only, GPU 1. Progress: logs/pipeline_followups_1111.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
log() { echo "[$(date '+%F %T')] $*"; }
q() { grep --line-buffered -viE "warn|Loading" | tail -1; }
data() { case $1 in qca_test) echo data/processed/pisco_qca_test1000.jsonl;; swap2_sub) echo data/processed/qca_swap_v2_test1000.jsonl;;
  webqa2n1000) echo data/processed/webqa5v2_test1000.jsonl;; fresh1000) echo data/processed/fresh_test1000.jsonl;; esac; }

# run <tag> <backbone dir> <reader ckpt> <refined-vector root> <gen ckpt> <recon_eval jsonl dir/prefix or ""> <sets...>
run() {
  local tag=$1 M=$2 R=$3 MEM=$4 GEN=$5 RECON=$6; shift 6
  for t in "$@"; do
    local d=$(data $t) sw=""; [ $t = swap2_sub ] && sw=--swap
    log "$tag $t"
    local rec=""
    if [ -n "$RECON" ]; then  # start reconstruction for the distortion / readout split
      rec=${RECON}${t}${RSUF}.jsonl
      [ -f $rec ] || $PY scripts/recon_eval.py --ckpt $RCKPT --data $d --name ${t}${RSUF} $ROPT 2>&1 | q
    fi
    $PY scripts/reader_margin.py --ckpt $R --data $d --name conf_$t 2>&1 | q
    $PY scripts/reader_margin.py --ckpt $R --data $d --name conf_${t}_refk10 --mem_dir $MEM/$t 2>&1 | q
    $PY scripts/refine_confidence.py --name ${tag}_$t --qa $R/qa_eval/$t --margin $R/reader_margin/conf_$t \
      --upper $M/uncompressed/qa_eval/$t.jsonl ${rec:+--recon $rec}
    $PY scripts/recon_signal.py --gen_ckpt $GEN --start_ckpt $R --mem_dir $MEM/$t --data $d --name ${tag}_$t $sw 2>&1 | q
    $PY scripts/recon_reader_link.py --name ${tag}_$t --signal results/recon_signal/${tag}_$t.jsonl \
      --margin $R/reader_margin/conf_$t --qa $R/qa_eval/$t
  done
}
SETS="qca_test swap2_sub webqa2n1000 fresh1000"
while kill -0 2806289 2>/dev/null; do sleep 30; done

# Qwen ICAE-like: generator frozen, so the original generator reads its vectors (recon_eval --original_generator)
Q=ckpt/Qwen3.5-4B_Qwen3.5-4B; B=$Q/qa_B_distill_from1400/final
RCKPT=$B RSUF=_origgen ROPT=--original_generator run icae $Q $B $B/refined_k10 $Q/recon/step-1400 $B/recon_eval/ $SETS

# Llama: Recon-Comp (start = recon compressor), ICAE-like, PISCO-like (no split)
L=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct; LR=$L/recon/step-1400
RCKPT=$LR RSUF= ROPT= run llama_rc $L $L/qa_C_distill_from1400/final $LR/refined_k10 $LR $LR/recon_eval/ $SETS
LB=$L/qa_B_distill_from1400/final
RCKPT=$LB RSUF=_origgen ROPT=--original_generator run llama_icae $L $LB $LB/refined_k10 $LR $LB/recon_eval/ $SETS
run llama_joint $L $L/qa_D_distill_from1400/final $L/qa_D_distill_from1400/final/refined_k10 $LR "" $SETS

# Qwen 24-vector Recon-Comp (no Fresh refined vectors)
R24=$Q/recon_mem24/step-1400
RCKPT=$R24 RSUF= ROPT= run rc24 $Q $Q/qa_C_distill_mem24_from1400/final $R24/refined_k10 $R24 $R24/recon_eval/ \
  qca_test swap2_sub webqa2n1000
log "done"
