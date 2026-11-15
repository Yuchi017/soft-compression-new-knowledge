#!/bin/bash
# Strong base for every model of the main table (decided 2026-11-03): ICAE-like and PISCO-like, Qwen and Llama,
# continued on the 150k unused Wikipedia training questions (data/newdata/wiki_more.jsonl, 1 epoch, 1175 steps,
# distillation targets from each backbone's own raw-passage generator), then Wiki / Swap-Org / Swap-Sub / NQ-Swap /
# Fresh / Web QA with and without K=10 refinement (original generator for PISCO-like). Qwen PISCO-like =
# qa_D_wikimore (already trained; only Swap-Org missing).
# Started by scripts/wait_then_strong_all.sh. Log: logs/pipeline_strong_all.log
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}
D=data/processed; N=data/newdata
Q=ckpt/Qwen3.5-4B_Qwen3.5-4B; L=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
log() { echo "[$(date '+%F %T')] $*"; }
declare -A TEST=([wiki]=$D/pisco_qca_test1000.jsonl [swaporg]=$D/qca_swap_v2_test1000.jsonl [swap]=$D/qca_swap_v2_test1000.jsonl \
  [nqswap]=$D/std_nqswap_test1000.jsonl [fresh]=$D/fresh_test1000.jsonl [webqa]=$D/webqa5v2_test1000.jsonl)
declare -A NAME=([wiki]=qca_test [swaporg]=swap2_org [swap]=swap2_sub [nqswap]=std_nqswap [fresh]=fresh1000 [webqa]=webqa2n1000)
evalset() {  # ckpt set ext
  local c=$1 t=$2 ext=$3 n=${NAME[$2]} f=""
  [ $t = swaporg ] && f="--field org_context"
  [ -f $c/qa_eval/$n.summary.json ] || { echo -n "$c "; $PYT scripts/qa_eval.py --ckpt $c --name $n --data ${TEST[$t]} $f 2>&1 | grep -v Warning | tail -1; }
  [ -f $c/refined_k10/$n/meta.json ] || $PYT scripts/refine_dump.py --ckpt $c --data ${TEST[$t]} $f --steps 10 --batch_size 16 \
    --shard_size 1008 --check 0 $ext --out $c/refined_k10/$n 2>&1 | grep -E "Error"
  [ -f $c/qa_eval/${n}_refk10.summary.json ] || { echo -n "$c "; $PYT scripts/qa_eval.py --ckpt $c --name ${n}_refk10 --data ${TEST[$t]} $f \
    --mem_dir $c/refined_k10/$n 2>&1 | grep -v Warning | tail -1; }
}
evalall() { for t in wiki swaporg swap nqswap fresh webqa; do evalset $1 $t "$2"; done; }
trainmore() {  # out init setup teacher
  log "train $1"
  [ -d $1/final ] || PYTHONUNBUFFERED=1 $PYT scripts/train.py --stage qa --setup $3 --init $2 --train $N/wiki_more.jsonl \
    --max_steps 1175 --save_steps 350 --eval_steps 350 --answers $4 --out $1 > logs/$(basename $(dirname $1))_$(basename $1).log 2>&1
  [ -d $1/final ] || { log "training $1 failed"; return 1; }
}

log "Qwen PISCO-like strong (qa_D_wikimore): remaining sets"
evalall $Q/qa_D_wikimore/final --original_generator

log "Qwen ICAE-like strong"
trainmore $Q/qa_B_wikimore $Q/qa_B_distill_from1400/final B $N/teacher_wiki_more_all.jsonl && evalall $Q/qa_B_wikimore/final ""

log "Llama teacher answers for wiki_more"
[ -f $N/teacher_wiki_more_llama.jsonl ] || $PYT scripts/qa_teacher.py --backbone unsloth/Llama-3.2-3B-Instruct --data $N/wiki_more.jsonl \
  --out $N/teacher_wiki_more_llama.jsonl 2>&1 | grep -v Warning | tail -1
python3 - <<PY
import json
with open("$N/teacher_wiki_more_llama_all.jsonl", "w") as f:
    for p in ("$N/teacher_wiki_more_llama.jsonl", "$D/qa_teacher_Llama-3.2-3B-Instruct_train44800_val500.jsonl"):
        for l in open(p):
            r = json.loads(l); t = r["target"]
            if "think>" in t: r["target"] = t.split("</think>")[-1].replace("<think>", "").strip()
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
PY
log "Llama PISCO-like strong"
trainmore $L/qa_D_wikimore $L/qa_D_distill_from1400/final D $N/teacher_wiki_more_llama_all.jsonl && evalall $L/qa_D_wikimore/final --original_generator
log "Llama ICAE-like strong"
trainmore $L/qa_B_wikimore $L/qa_B_distill_from1400/final B $N/teacher_wiki_more_llama_all.jsonl && evalall $L/qa_B_wikimore/final ""
log "strong all done"
