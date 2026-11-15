#!/bin/bash
# Training questions for the "train on the new data" baseline (API only, no GPU): Web QA-style questions on 6,000
# FineFineWeb TRAIN passages (documents disjoint from the Web QA test passages), written by DeepSeek-V4-Pro and judged
# by Kimi-K2.6 exactly as Web QA v2 (scripts/gen_webqa.py --version 2, scripts/judge_webqa.py).
# Log: logs/pipeline_newdata_gen.log
cd "$(dirname "$0")/.."
N=data/newdata
log() { echo "[$(date '+%F %T')] $*"; }
log questions; python3 scripts/gen_webqa.py --data $N/webqa_train_passages6000.jsonl --version 2 --workers 8 --out $N/webqa_train_candidates.jsonl 2>&1 | tail -2
log judge; python3 scripts/judge_webqa.py --data $N/webqa_train_candidates.jsonl --workers 8 --out $N/webqa_train_judged.jsonl 2>&1 | tail -2
log done
