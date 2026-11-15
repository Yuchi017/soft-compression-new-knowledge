#!/bin/bash
# More Web QA training questions for the Web QA scaling curve (API only, no GPU): the remaining 14,100 FineFineWeb
# TRAIN passages (all of finefineweb_train not used by pipeline_newdata_gen.sh; documents disjoint from the Web QA
# test passages), same generator prompt (v2) / judge as pipeline_newdata_gen.sh (DeepSeek-V4-Pro, Kimi-K2.6).
# Resumed 2026-11-03 after a stop at 11,859 (finished ids are skipped). Log: logs/pipeline_newdata_gen2.log
cd "$(dirname "$0")/.."
N=data/newdata
log() { echo "[$(date '+%F %T')] $*"; }
log questions; python3 scripts/gen_webqa.py --data $N/webqa_train_passages14100.jsonl --version 2 --workers 16 --out $N/webqa_train_candidates2.jsonl 2>&1 | tail -2
log judge; python3 scripts/judge_webqa.py --data $N/webqa_train_candidates2.jsonl --workers 16 --out $N/webqa_train_judged2.jsonl 2>&1 | tail -2
log done
