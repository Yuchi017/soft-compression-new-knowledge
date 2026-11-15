#!/bin/bash
# Completes the Llama start x generator grid (paper tab:startgen-llama): the PISCO-like column, the "reader itself"
# row, and a Swap-Sub column for every cell. Log: logs/pipeline_startgen_llama2.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
FB=$M/qa_B_distill_from1400/final; FC=$M/qa_C_distill_from1400/final; FD=$M/qa_D_distill_from1400/final
R=$M/recon/step-1400
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # ckpt name data mem_dir
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 --mem_dir $4 2>&1 | grep --line-buffered -v Warning | tail -1
}
dump() { [ -f $3/meta.json ] || $PY scripts/dump_vectors.py $1 $2 $3 2>&1 | grep -E "stored|Error"; }
cross() { [ -f $4/meta.json ] || $PY scripts/refine_cross.py --start_ckpt $1 --gen_ckpt $2 --data $3 --out $4 2>&1 | grep -E "check|stored|Error"; }
for t in "qca_test data/processed/pisco_qca_test1000.jsonl" "swap2_sub data/processed/qca_swap_v2_test1000.jsonl"; do
  read n T <<< "$t"
  log "== $n: unrefined and refined stores"
  dump $R $T $R/refined_k0/$n
  dump $FD $T $FD/refined_k0/$n
  [ -f $R/refined_k10/$n/meta.json ] || $PY scripts/refine_dump.py --ckpt $R --data $T --steps 10 --batch_size 16 \
    --shard_size 1008 --check 200 --out $R/refined_k10_v2/$n 2>&1 | grep -E "check|Error"
  R10=$R/refined_k10/$n; [ -f $R10/meta.json ] || R10=$R/refined_k10_v2/$n
  log "$n: PISCO-like reader on step-1400 vectors"
  qa $FD ${n}_v1400 $T $R/refined_k0/$n
  qa $FD ${n}_v1400_refk10 $T $R10
  log "$n: reader itself"
  cross $FC $FC $T $FC/refined_k10_Cgen/$n; qa $FC ${n}_refk10_Cgen $T $FC/refined_k10_Cgen/$n
  cross $FD $FD $T $FD/refined_k10_Dgen/$n; qa $FD ${n}_refk10_Dgen $T $FD/refined_k10_Dgen/$n
  log "$n: other reader (PISCO-like via Recon's)"
  cross $FD $FC $T $FD/refined_k10_Cgen/$n; qa $FD ${n}_refk10_Cgen $T $FD/refined_k10_Cgen/$n
  if [ $n = swap2_sub ]; then
    log "$n: remaining cells already done on Wiki"
    qa $FB ${n}_v1400 $T $R/refined_k0/$n
    qa $FB ${n}_v1400_refk10 $T $R10
    qa $FC ${n}_vD $T $FD/refined_k0/$n
    qa $FC ${n}_vD_refk10 $T $FD/refined_k10/$n
    cross $FC $FD $T $FC/refined_k10_Dgen/$n; qa $FC ${n}_refk10_Dgen $T $FC/refined_k10_Dgen/$n
    cross $FB $FC $T $FB/refined_k10_Cgen/$n; qa $FB ${n}_refk10_Cgen $T $FB/refined_k10_Cgen/$n
  fi
done
log "startgen llama2 done"
