#!/bin/bash
# Fills the start x generator table (paper Table tab:startgen, Qwen, Wiki test), then PISCO K up to 100 on Web QA v1.
#  - readers on another compressor's vectors: Frozen-Gen reader on step-1400 vectors; Frozen-Comp reader on Joint's
#  - refinement through another regime's reader: Frozen-Comp's vectors via Joint's reader; Frozen-Gen's via Frozen-Comp's
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
T=data/processed/pisco_qca_test1000.jsonl
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
R=$M/recon/step-1400
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # ckpt name mem_dir
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $T --mem_dir $3 2>&1 | grep --line-buffered -v Warning | tail -1
}
log "Frozen-Gen reader on step-1400 vectors"
qa $FB qca_test_v1400 $R/refined_k0/qca_test
qa $FB qca_test_v1400_refk10 $R/refined_k10/qca_test
log "Frozen-Comp reader on Joint's vectors"
[ -f $FD/refined_k0/qca_test/meta.json ] || $PY scripts/dump_vectors.py $FD $T $FD/refined_k0/qca_test 2>&1 | grep stored
qa $FC qca_test_vD $FD/refined_k0/qca_test
qa $FC qca_test_vD_refk10 $FD/refined_k10/qca_test
log "Frozen-Comp vectors refined through Joint's reader"
[ -f $FC/refined_k10_Dgen/qca_test/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FC --gen_ckpt $FD --data $T \
  --out $FC/refined_k10_Dgen/qca_test 2>&1 | grep -E "check|stored|Error"
qa $FC qca_test_refk10_Dgen $FC/refined_k10_Dgen/qca_test
log "Frozen-Gen vectors refined through Frozen-Comp's reader"
[ -f $FB/refined_k10_Cgen/qca_test/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FB --gen_ckpt $FC --data $T \
  --out $FB/refined_k10_Cgen/qca_test 2>&1 | grep -E "check|stored|Error"
qa $FB qca_test_refk10_Cgen $FB/refined_k10_Cgen/qca_test
log "PISCO, Web QA v1 (dev), K up to 100 on 100 questions"
${PY_PISCO:-python} scripts/pisco_webqa5.py --n 100 --batch_size 4 --check 0 --no_text \
  --lr 1e-2 --steps 100 --snap 10,30,50 --name webqa5v1_n100_k100 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
log done
