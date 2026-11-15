#!/bin/bash
# Wait for the pisco_qca answerability judge, then re-split (answerable only) and verify no overlap.
# Progress / results: logs/after_judge_split.log
cd "$(dirname "$0")/.."
until grep -qE "^pisco_qca:|FAILED pisco_qca" logs/run_answerability.log; do sleep 60; done
grep -E "pisco_qca" logs/run_answerability.log
if grep -q "FAILED pisco_qca" logs/run_answerability.log; then echo "judge failed, not splitting"; exit 1; fi
echo "[$(date '+%F %T')] split (answerable only)"
${PY_PISCO:-python} scripts/split_pisco_qca.py
echo "[$(date '+%F %T')] overlap check"
${PY_PISCO:-python} scripts/check_split_overlap.py
echo "[$(date '+%F %T')] done"
