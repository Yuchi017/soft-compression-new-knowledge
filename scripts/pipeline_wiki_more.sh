#!/bin/bash
# More familiar-data training: does more Wiki QA training close the gap on new data, and what is left for
# refinement at each stage? PISCO-like (qa_D_distill_from1400, 44,800 Wiki questions) trained on the remaining
# 150,401 pisco_qca_train questions (data/newdata/wiki_more.jsonl, never used before), 1 epoch, 128 rows/step,
# distillation targets from the uncompressed generator. Checkpoints every 350 steps (= +44,800 questions):
# totals 89.6k / 134k / 179k / 195k (final; linear decay, so the middle checkpoints are not annealed).
# Each checkpoint: Wiki with and without K=10 refinement (original generator); other sets later from the checkpoints.
# Log: logs/pipeline_wiki_more.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B; FD=$M/qa_D_distill_from1400/final; OUT=$M/qa_D_wikimore
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [webqa]=$D/webqa5v2_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swap]=swap2_sub [webqa]=webqa2n1000 [fresh]=fresh1000)
qa() {  # ckpt set [suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}
log "teacher answers for $N/wiki_more.jsonl"
[ -f $N/teacher_wiki_more.jsonl ] || $PYT scripts/qa_teacher.py --data $N/wiki_more.jsonl --out $N/teacher_wiki_more.jsonl 2>&1 | grep -v Warning | tail -1
n_bad=$(grep -c "think>" $N/teacher_wiki_more.jsonl); log "teacher answers with think tags: $n_bad"
[ "$n_bad" = 0 ] || python3 - <<PY
import json
src, dst = "$N/teacher_wiki_more.jsonl", "$N/teacher_wiki_more_clean.jsonl"
with open(dst, "w") as f:
    for l in open(src):
        r = json.loads(l); t = r["target"]
        if "think>" in t: r["target"] = t.split("</think>")[-1].replace("<think>", "").strip()
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
T=$N/teacher_wiki_more.jsonl; [ "$n_bad" = 0 ] || T=$N/teacher_wiki_more_clean.jsonl
# the validation rows (pisco_qca_val) need targets too: add the original distillation file (train44800 + val500)
cat $T $D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl > $N/teacher_wiki_more_all.jsonl; T=$N/teacher_wiki_more_all.jsonl
log "train $OUT"
[ -d $OUT/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup D --init $FD --train $N/wiki_more.jsonl \
  --max_steps 1175 --save_steps 350 --eval_steps 350 --answers $T --out $OUT > logs/qa_D_wikimore.log 2>&1
[ -d $OUT/final ] || { log "training $OUT failed"; exit 1; }
for c in step-350 step-700 step-1050 final; do
  for t in wiki; do  # other sets later from the saved checkpoints
    qa $OUT/$c $t
    [ -f $OUT/$c/refined_k10/${NAME[$t]}/meta.json ] || $PYT scripts/refine_dump.py --ckpt $OUT/$c --data ${TEST[$t]} \
      --steps 10 --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $OUT/$c/refined_k10/${NAME[$t]} 2>&1 | grep -E "Error"
    qa $OUT/$c $t _refk10
  done
done
log "wiki more done"
