#!/bin/bash
# Continuation of scripts/pipeline_qa_DR.sh (stopped while qa_DR_distill was training, to drop the swap v1
# evaluations): wait for that training (pid 3030579), train D_cont, evaluate on qca_test only, then the swap v2
# LLM judge (scripts/judge_swap.py), then setup B (scripts/pipeline_qa_B.sh, also qca_test only).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
F=$M/qa_D_distill_from1400/final
R=$F/refined_k10
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 3030579 2>/dev/null; do sleep 30; done
[ -d $M/qa_DR_distill/final ] || { log "qa_DR_distill training failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_DR_distill.log
log train $M/qa_Dcont_distill
[ -d $M/qa_Dcont_distill/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup C --init $F --n_train 17920 \
    --max_steps 140 --eval_steps 70 --save_steps 70 --answers $A --out $M/qa_Dcont_distill \
    > logs/Qwen3.5-4B_Qwen3.5-4B_qa_Dcont_distill.log 2>&1
[ -d $M/qa_Dcont_distill/final ] || { log "training qa_Dcont_distill failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_Dcont_distill.log
qa() {  # ckpt name data [mem_dir]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $3 ${4:+--mem_dir $4} 2>&1 | grep -v Warning | tail -1
}
log eval, qca_test only
qa $M/qa_DR_distill/final qca_test_refk10 $D/pisco_qca_test1000.jsonl $R/qca_test
qa $M/qa_Dcont_distill/final qca_test_refk10 $D/pisco_qca_test1000.jsonl $R/qca_test
qa $M/qa_Dcont_distill/final qca_test $D/pisco_qca_test1000.jsonl
log judge swap v2
python scripts/judge_swap.py 2>&1 | grep -E "^judge|^final|Error"
log setup B
bash scripts/pipeline_qa_B.sh
log done
