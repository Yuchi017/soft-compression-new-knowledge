#!/bin/bash
# Remaining paper experiments, run one after another on GPU 1 after scripts/run_pisco_k100_part2.sh (PISCO K sweep,
# own K sweep, masked-loss refinement):
#  A. Web QA v2 (test, gold passage only) for Qwen: uncompressed, closed-book, zero-shot and the three regimes, each
#     with and without refinement (K=10, original generator, own compressor start)
#  B. start x generator grid on Swap-Sub (Qwen): refinement through another regime's reader; readers on another
#     compressor's vectors
#  C. PISCO on Web QA v2 (5 passages), 1,000 questions (seed 0), refinement through base Mistral, K=50 (the peak of
#     the K sweeps on v1 and on 200 v2 questions), with upper bound and closed-book
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
R=$M/recon/step-1400
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
D=data/processed
W=$D/webqa5v2_test.jsonl
S=$D/qca_swap_v2_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # ckpt name data [mem_dir] [extra args...]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 ${4:+--mem_dir $4} "${@:5}" 2>&1 | grep --line-buffered -v Warning | tail -1
}
ref() {  # ckpt name data [extra args]
  [ -f $1/refined_k10/$2/meta.json ] || $PY scripts/refine_dump.py --ckpt $1 --data $3 --steps 10 --batch_size 16 \
    --shard_size 2048 --check 200 --out $1/refined_k10/$2 "${@:4}" 2>&1 | grep --line-buffered -E "check|Error"
}
while kill -0 2701700 2>/dev/null; do sleep 60; done

log "answer signal along the Frozen-Comp K trajectory (Wiki, Swap-Sub 200)"
$PY scripts/answer_signal.py --ckpt $R --ksweep $R/ksweep/qca_test200 --data $D/pisco_qca_test200.jsonl 2>&1 | grep --line-buffered -E "K=|Error|Traceback"
$PY scripts/answer_signal.py --ckpt $R --ksweep $R/ksweep/swap2_sub200 --data $D/qca_swap_v2_test200.jsonl --swap 2>&1 | grep --line-buffered -E "K=|Error|Traceback"

log "masked-loss refinement on Swap-Sub at K=30 (QA still rises after reconstruction is perfect)"
for part in entity nonentity random full; do
  O=$R/refined_k30_$part/swap2_sub
  if [ $part = full ]; then
    [ -f $O/meta.json ] || $PY scripts/refine_dump.py --ckpt $R --data $S --steps 30 --batch_size 16 --shard_size 1008 \
      --check 0 --out $O 2>&1 | grep -E "Error"
  else
    [ -f $O/meta.json ] || $PY scripts/refine_masked.py --ckpt $R --data $S --part $part --steps 30 --out $O 2>&1 | grep -E "stored|Error"
  fi
  qa $FC swap2_sub_refk30_$part $S $O
done

log "K sweep, K inner loop (running accuracy for every K), Joint and Frozen-Comp, 200 Wiki / Swap-Sub"
for F in $FD $FC; do
  for t in "qca_test200 $D/pisco_qca_test200.jsonl" "swap2_sub200 $D/qca_swap_v2_test200.jsonl"; do
    read name data <<< "$t"
    [ -f $F/ksweep/$name.summary.json ] || $PY scripts/ksweep_online.py --ckpt $F --data $data --name $name 2>&1 \
      | grep --line-buffered -E "^[0-9]+/|Error|Traceback"
  done
done

log "A. Web QA v2, Qwen, gold passage"
[ -f $M/closed_book/qa_eval/webqa2.summary.json ] || $PY scripts/closed_book.py --data $W --name webqa2 2>&1 | grep -v Warning | tail -1
qa $M/uncompressed webqa2 $W "" --uncompressed Qwen/Qwen3.5-4B
ref $R webqa2 $W
ref $FB webqa2 $W
ref $FD webqa2 $W --original_generator
qa $R webqa2 $W; qa $R webqa2_refk10 $W $R/refined_k10/webqa2
for F in $FB $FC $FD; do
  qa $F webqa2 $W
  mem=$F/refined_k10/webqa2; [ $F = $FC ] && mem=$R/refined_k10/webqa2
  qa $F webqa2_refk10 $W $mem
done

log "B. start x generator on Swap-Sub"
[ -f $FC/refined_k10_Dgen/swap2_sub/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FC --gen_ckpt $FD --data $S \
  --out $FC/refined_k10_Dgen/swap2_sub 2>&1 | grep -E "check|stored|Error"
qa $FC swap2_sub_refk10_Dgen $S $FC/refined_k10_Dgen/swap2_sub
[ -f $FB/refined_k10_Cgen/swap2_sub/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FB --gen_ckpt $FC --data $S \
  --out $FB/refined_k10_Cgen/swap2_sub 2>&1 | grep -E "check|stored|Error"
qa $FB swap2_sub_refk10_Cgen $S $FB/refined_k10_Cgen/swap2_sub
[ -f $FD/refined_k10_Cgen/swap2_sub/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $FD --gen_ckpt $FC --data $S \
  --out $FD/refined_k10_Cgen/swap2_sub 2>&1 | grep -E "check|stored|Error"
qa $FD swap2_sub_refk10_Cgen $S $FD/refined_k10_Cgen/swap2_sub
[ -f $FD/refined_k0/swap2_sub/meta.json ] || $PY scripts/dump_vectors.py $FD $S $FD/refined_k0/swap2_sub 2>&1 | grep stored
[ -f $R/refined_k0/swap2_sub/meta.json ] || $PY scripts/dump_vectors.py $R $S $R/refined_k0/swap2_sub 2>&1 | grep stored
qa $FC swap2_sub_vD $S $FD/refined_k0/swap2_sub
qa $FC swap2_sub_vD_refk10 $S $FD/refined_k10/swap2_sub
qa $FD swap2_sub_v1400 $S $R/refined_k0/swap2_sub
qa $FD swap2_sub_v1400_refk10 $S $R/refined_k10/swap2_sub

log "C. PISCO, Web QA v2 (test), 1,000 questions, K=50"
${PY_PISCO:-python} scripts/pisco_webqa5.py --data $W --n 1000 --batch_size 4 --check 100 \
  --lr 1e-2 --steps 50 --name webqa5v2_n1000_k50 2>&1 | grep --line-buffered -v -i -E "warn|embeddings|Loading|adapter|nb parameters"
log done
