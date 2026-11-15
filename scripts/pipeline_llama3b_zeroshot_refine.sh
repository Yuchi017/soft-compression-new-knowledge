#!/bin/bash
# Llama-3.2-3B-Instruct recon/step-1400 without QA training (zero-shot reader = original generator): QA on the
# compressor's vectors vs refined vectors (K=10, lr 1e-2) on Wiki and swap v2 sub/org, as the Qwen zero-shot row.
# Runs next to scripts/pipeline_llama3b_analysis.sh on GPU 1, so refine with batch 8.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
C=$M/recon/step-1400
D=data/processed
log() { echo "[$(date '+%F %T')] $*"; }
qa() {  # name data field [mem_dir]
  [ -f $C/qa_eval/$1.summary.json ] || $PY scripts/qa_eval.py --ckpt $C --name $1 --data $2 --field $3 \
    ${4:+--mem_dir $4} 2>&1 | grep -v Warning | tail -1
}
for t in "qca_test $D/pisco_qca_test1000.jsonl context" "swap2_sub $D/qca_swap_v2_test1000.jsonl context" \
         "swap2_org $D/qca_swap_v2_test1000.jsonl org_context"; do
  read name data field <<< "$t"
  log "$name: refine"
  [ -f $C/refined_k10/$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $C --data $data --field $field --steps 10 \
    --batch_size 8 --shard_size 1008 --check 200 --out $C/refined_k10/$name 2>&1 | grep -E "check|Error"
  log "$name: QA"
  qa $name $data $field
  qa ${name}_refk10 $data $field $C/refined_k10/$name
done
log done
