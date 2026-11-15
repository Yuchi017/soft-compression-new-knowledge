#!/bin/bash
# 2026-11-11: stop pipeline_refineqa_1111 after the Web QA oracle eval, then resume the seed pipeline.
cd "$(dirname "$0")/.."
until [ -f ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final/qa_eval/webqa2n1000_qa_oracle.summary.json ]; do sleep 20; done
pkill -TERM -P 3283689; kill 3283689 2>/dev/null; sleep 3
pkill -f "refine_qa.py" ; pkill -f "qa_eval.py --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final --name qca_test_qa_oracle"; sleep 5
rm -rf ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final/refined_k10_qa_oracle/qca_test
echo "[$(date '+%F %T')] refine_qa stopped after Web QA oracle (by request); seed pipeline resumed" >> logs/pipeline_refineqa_1111.log
mv scripts/pipeline_seeds_v2.sh.hold scripts/pipeline_seeds_v2.sh
echo "[$(date '+%F %T')] resumed after Claude's geometry / grad_align / oracle runs" >> logs/pipeline_seeds_v2.log
nohup bash scripts/pipeline_seeds_v2.sh >> logs/pipeline_seeds_v2.log 2>&1 &
echo started seeds
