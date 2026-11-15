#!/bin/bash
# icae_like (setup B) QA training that keeps reconstruction: loss = QA + 1.0 x reconstruction from the same vectors
# (--recon_weight 1). Same data / steps / LR as qa_B_distill_from1400. B's generator is the frozen original one, so
# the QA generator's own reconstruction and refinement are the original generator's.
# qca_test: QA (B vectors), reconstruction, QA (refined, K=10).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
D=data/processed
A=$D/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl
T=$D/pisco_qca_test1000.jsonl
Q=$M/qa_B_distill_recon1_from1400
F=$Q/final
log() { echo "[$(date '+%F %T')] $*"; }
log train $Q
[ -d $F ] || PYTHONUNBUFFERED=1 $PY scripts/train.py --stage qa --setup B --init $M/recon/step-1400 --n_train 44800 \
  --max_steps 350 --eval_steps 70 --save_steps 70 --answers $A --recon_weight 1.0 --out $Q \
  > logs/Qwen3.5-4B_Qwen3.5-4B_qa_B_distill_recon1_from1400.log 2>&1
[ -d $F ] || { log "training failed, abort"; exit 1; }
grep -oE "\[step [0-9]+\] QA Match on [0-9]+ val rows: [0-9.]+" logs/Qwen3.5-4B_Qwen3.5-4B_qa_B_distill_recon1_from1400.log | tr '\n' ' '; echo
log QA, B vectors
$PY scripts/qa_eval.py --ckpt $F --name qca_test --data $T 2>&1 | grep -v Warning | tail -1
log the generator rewrites the passage
$PY scripts/recon_eval.py --ckpt $F --data $T --name qca_test_qagen 2>&1 | grep "qca_test_qagen ("
log refine, K=10
[ -f $F/refined_k10/qca_test/meta.json ] || $PY scripts/refine_dump.py --ckpt $F --data $T --steps 10 --batch_size 16 \
  --shard_size 1008 --check 200 --out $F/refined_k10/qca_test 2>&1 | grep -E "check|Error"
$PY scripts/qa_eval.py --ckpt $F --name qca_test_refk10 --data $T --mem_dir $F/refined_k10/qca_test 2>&1 | grep -v Warning | tail -1
log done
