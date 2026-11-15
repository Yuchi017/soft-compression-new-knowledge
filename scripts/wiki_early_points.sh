#!/bin/bash
# Early points of the Wiki QA training curve (tab: Wiki training amount): PISCO-like (qa_D_distill_from1400)
# step-70 (~9k questions) and step-210 (~27k), Wiki test with and without K=10 refinement (original generator),
# same commands as scripts/pipeline_wiki_more.sh. Then resumes the queue (scripts/pipeline_lr_sweep.sh).
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PYT=${PY_TRAIN:-python}; W=data/processed/pisco_qca_test1000.jsonl
for c in step-70 step-210; do O=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/$c
  [ -f $O/qa_eval/qca_test.summary.json ] || { echo -n "$O "; $PYT scripts/qa_eval.py --ckpt $O --name qca_test --data $W 2>&1 | grep -v Warning | tail -1; }
  [ -f $O/refined_k10/qca_test/meta.json ] || $PYT scripts/refine_dump.py --ckpt $O --data $W --steps 10 --batch_size 16 --shard_size 1008 --check 0 --original_generator --out $O/refined_k10/qca_test 2>&1 | grep -E "Error"
  [ -f $O/qa_eval/qca_test_refk10.summary.json ] || { echo -n "$O "; $PYT scripts/qa_eval.py --ckpt $O --name qca_test_refk10 --data $W --mem_dir $O/refined_k10/qca_test 2>&1 | grep -v Warning | tail -1; }
done
echo "[$(date '+%F %T')] early points done; resuming queue"
bash scripts/pipeline_lr_sweep.sh >> logs/pipeline_lr_sweep.log 2>&1
