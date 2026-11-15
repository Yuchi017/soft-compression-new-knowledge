#!/bin/bash
# Fills the Llama-3.2-3B-Instruct block of the main table after scripts/pipeline_llama3b_qa.sh (C, D):
# closed-book on swap2_sub, icae_like (setup B: compressor trained, decoder frozen = original generator, so plain
# refinement) with QA eval, then Needs-passage (Wiki questions Llama misses closed-book) for every Llama row.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
B=unsloth/Llama-3.2-3B-Instruct
M=ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct
R=$M/recon/step-1400
D=data/processed
A=$D/qa_teacher_Llama-3.2-3B-Instruct_train44800_val500.jsonl
S=$D/qca_swap_v2_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
while kill -0 4130184 2>/dev/null; do sleep 60; done
log "closed-book swap2_sub"
[ -f $M/closed_book/qa_eval/swap2_sub.summary.json ] || $PY scripts/closed_book.py --backbone $B --data $S --name swap2_sub \
  2>&1 | grep -v Warning | tail -1
Q=$M/qa_B_distill_from1400
log "train $Q"
[ -d $Q/final ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup B --init $R --n_train 44800 \
  --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --out $Q > logs/Llama-3.2-3B-Instruct_qa_B_distill_from1400.log 2>&1
[ -d $Q/final ] || { log "training $Q failed, abort"; exit 1; }
F=$Q/final
for t in "qca_test $D/pisco_qca_test1000.jsonl context" "swap2_sub $S context" "swap2_org $S org_context"; do
  read name data field <<< "$t"
  [ -f $F/refined_k10/$name/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $data --field $field --steps 10 \
    --batch_size 16 --shard_size 1008 --check 200 --out $F/refined_k10/$name 2>&1 | grep -E "check|Error"
  log "B $name: QA"
  for x in "$name " "${name}_refk10 $F/refined_k10/$name"; do
    read n mem <<< "$x"
    [ -f $F/qa_eval/$n.summary.json ] || $PY scripts/qa_eval.py --ckpt $F --name $n --data $data --field $field \
      ${mem:+--mem_dir $mem} 2>&1 | grep -v Warning | tail -1
  done
done
log "Needs-passage"
$PY - <<'EOF'
import json, os
M = "ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"
load = lambda p: {json.loads(l)["id"]: bool(json.loads(l)["match"]) for l in open(p)}
cb = load(f"{M}/closed_book/qa_eval/qca_test.jsonl")
need = {k for k, v in cb.items() if not v}
rows = {"uncompressed": f"{M}/uncompressed/qa_eval/qca_test.jsonl"}
for name, ck in [("zero-shot", "recon/step-1400"), ("B", "qa_B_distill_from1400/final"),
                 ("C", "qa_C_distill_from1400/final"), ("D", "qa_D_distill_from1400/final")]:
    rows[name] = f"{M}/{ck}/qa_eval/qca_test.jsonl"
    rows[name + "+ref"] = f"{M}/{ck}/qa_eval/qca_test_refk10.jsonl"
out = {"n_all": len(cb), "n_need": len(need)}
for name, p in rows.items():
    if os.path.exists(p):
        m = load(p)
        out[name] = {"all": sum(m.values()) / len(m), "need": sum(m[k] for k in need) / len(need)}
        print(f"{name:14s} all {out[name]['all']:.3f}  need {out[name]['need']:.3f}")
print(f"Needs-passage: {len(need)} of {len(cb)}")
json.dump(out, open("results/needs_passage_llama3b.json", "w"), indent=1)
EOF
log done
