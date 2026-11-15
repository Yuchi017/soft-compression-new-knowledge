#!/bin/bash
# Web QA scaling curve (main text, next to Swap): PISCO-like (qa_D) trained on all Web QA-style training questions
# mixed 1:1 with old Wiki QA, one run, 2 epochs; checkpoints at ~1k / 5k / 10k / 15k new questions seen, end of
# epoch 1 and final; each: Web QA with and without K=10 refinement (original generator) + Wiki.
# 1. wait for the API batch (scripts/pipeline_newdata_gen2.sh) and build the pool (scripts/build_newdata_webqa_big.py)
# 2. wait until the ICAE-like Swap 20k run (newdata_swap_mix20580_B) has finished its evaluations, then pause the
#    queue (scripts/pipeline_lr_sweep.sh chain), run steps 3-4 on GPU 1, and restart the queue (it skips finished runs)
# 3. teacher answers for the new questions; 4. train + evaluate
# Log: logs/pipeline_webqa_scale.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata; M=ckpt/Qwen3.5-4B_Qwen3.5-4B; FD=$M/qa_D_distill_from1400/final
OUT=$M/newdata_webqa_mixbig_D
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [webqa]=$D/webqa5v2_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [webqa]=webqa2n1000)
qa() {  # ckpt set [suffix]
  local nm=${NAME[$2]}$3
  [ -f $1/qa_eval/$nm.summary.json ] || { echo -n "$1 "; $PYT scripts/qa_eval.py --ckpt $1 --name $nm --data ${TEST[$2]} \
    ${3:+--mem_dir $1/refined_k10/${NAME[$2]}} 2>&1 | grep -v Warning | tail -1; }
}

log "waiting for the API batch"
while ! grep -q "done" logs/pipeline_newdata_gen2.log 2>/dev/null; do sleep 120; done
[ -f $N/webqa_newbig.jsonl ] || $PYT scripts/build_newdata_webqa_big.py 2>&1 | grep -v Warning
n=$(wc -l < $N/webqa_newbig.jsonl); log "new questions: $n"

log "waiting for newdata_swap_mix20580_B to finish its evaluations"
while [ ! -f $M/newdata_swap_mix20580_B/final/qa_eval/qca_test.summary.json ]; do sleep 60; done
sleep 20
log "pausing the queue"
for p in $(ps -eo pid,args | awk '/pipeline_lr_sweep.sh|pipeline_scale_extra.sh|scripts\/train.py|scripts\/qa_eval.py|scripts\/refine_dump.py/ && !/awk/ {print $1}'); do
  kill $p 2>/dev/null
done
sleep 10
for d in $M/newdata_swap_new20580_B; do  # a run the queue may have just started
  [ -d $d ] && [ ! -d $d/final ] && { mv $d ${d}_aborted1; [ -f logs/newdata_swap_new20580_B.log ] && mv logs/newdata_swap_new20580_B.log logs/newdata_swap_new20580_B_aborted1.log; log "moved partial $d to _aborted1"; }
done

log "teacher answers for the new questions"
[ -f $N/teacher_webqa_newbig_rest.jsonl ] || $PYT scripts/qa_teacher.py --data $N/webqa_newbig_rest.jsonl --out $N/teacher_webqa_newbig_rest.jsonl 2>&1 | grep -v Warning | tail -1
n_bad=$(grep -c "think>" $N/teacher_webqa_newbig_rest.jsonl); log "teacher answers with think tags: $n_bad"
python3 - <<PY
import json
with open("$N/teacher_webqa_allbig.jsonl", "w") as f:
    for p in ("$N/teacher_webqa_new.jsonl", "$N/teacher_webqa_newbig_rest.jsonl", "$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl"):
        for l in open(p):
            r = json.loads(l); t = r["target"]
            if "think>" in t: r["target"] = t.split("</think>")[-1].replace("<think>", "").strip()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY

steps=$(( (n * 4 / 128 + 15) / 16 * 16 ))         # 2 epochs over 2n rows at 128 rows/step, multiple of 16
ep1=$(( (n * 2 / 128 + 15) / 16 * 16 ))           # end of epoch 1
evals="16 80 160 240 $ep1"
log "train $OUT ($steps steps; evals at $evals and final)"
[ -d $OUT/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup D --init $FD --train $N/webqa_mixbig.jsonl \
  --max_steps $steps --save_steps 16 --eval_steps 16 --answers $N/teacher_webqa_allbig.jsonl --out $OUT > logs/newdata_webqa_mixbig_D.log 2>&1
[ -d $OUT/final ] || { log "training $OUT failed"; exit 1; }
for c in $evals final; do
  [ $c = final ] || c=step-$c
  [ -d $OUT/$c ] || continue
  qa $OUT/$c webqa
  [ -f $OUT/$c/refined_k10/webqa2n1000/meta.json ] || $PYT scripts/refine_dump.py --ckpt $OUT/$c --data ${TEST[webqa]} \
    --steps 10 --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $OUT/$c/refined_k10/webqa2n1000 2>&1 | grep -E "Error"
  qa $OUT/$c webqa _refk10
  qa $OUT/$c wiki
done
log "web qa scale done; restarting the queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
