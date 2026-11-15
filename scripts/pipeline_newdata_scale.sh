#!/bin/bash
# Does more labeled new-kind data help? ICAE-like (qa_B) trained further on 1,000 / all 20,580 Swap training
# questions (new data only; 5,000 = newdata_swap_new_B), 2 epochs, distillation targets; eval as
# scripts/pipeline_newdata_train.sh (Swap-Sub with and without K=10 refinement, Wiki, Web QA, Fresh).
# Run as the first step of scripts/pipeline_pisco_entity.sh (i.e. after the Swap / Web QA training runs).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B; FB=$M/qa_B_distill_from1400/final
OLD=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000)
qa() {  # ckpt set [suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
log "Fresh reconstruction from the reconstruction checkpoint (tab:entropy, answer kept)"
[ -f $M/recon/step-1400/recon_eval/fresh1000.summary.json ] || $PYT scripts/recon_eval.py --ckpt $M/recon/step-1400 \
  --data ${TEST[fresh]} --name fresh1000 2>&1 | grep -v Warning | tail -2
[ -f $N/swap_new1000.jsonl ] || head -1000 $N/swap_new.jsonl > $N/swap_new1000.jsonl
[ -f $N/swap_new20580.jsonl ] || python3 -c "
import ast, json
with open('$N/swap_new20580.jsonl', 'w') as f:
    for l in open('$D/qca_swap_train.jsonl'):
        r = json.loads(l); a = r['sub_answers']; a = ast.literal_eval(a) if isinstance(a, str) else a
        f.write(json.dumps({'id': r['id'], 'question': r['question'], 'context': r['context'], 'answers': a}, ensure_ascii=False) + '\n')"
log "teacher answers for all Swap training questions"
[ -f $N/teacher_swap_new20580.jsonl ] || $PYT scripts/qa_teacher.py --data $N/swap_new20580.jsonl --out $N/teacher_swap_new20580.jsonl 2>&1 | grep -v Warning | tail -1
cat $N/teacher_swap_new20580.jsonl $OLD > $N/teacher_swap_all20580.jsonl
for v in "1000 16 8" "20580 322 80"; do
  set -- $v; n=$1; steps=$2; save=$3
  out=$M/newdata_swap_new${n}_B
  log "train $out"
  [ -d $out/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup B --init $FB --train $N/swap_new$n.jsonl \
    --max_steps $steps --save_steps $save --eval_steps $save --answers $N/teacher_swap_all20580.jsonl --out $out \
    > logs/newdata_swap_new${n}_B.log 2>&1
  [ -d $out/final ] || { log "training $out failed"; continue; }
  qa $out/final swap
  [ -f $out/final/refined_k10/swap2_sub/meta.json ] || $PYT scripts/refine_dump.py --ckpt $out/final --data ${TEST[swap]} \
    --steps 10 --batch_size 16 --shard_size 1008 --check 0 --out $out/final/refined_k10/swap2_sub 2>&1 | grep -E "Error"
  qa $out/final swap _refk10
  for t in wiki webqa fresh; do qa $out/final $t; done
done
log "scale done"
