#!/bin/bash
# QA probe on qca_test + our Wikipedia answer swaps, for: uncompressed (upper bound), zero-shot (recon-only
# compressor + original generator) and the QA-trained decoder (setup C). Skips existing summaries unless FORCE=1.
# usage: GPU=1 bash scripts/run_qa_tests.sh [uncompressed zeroshot qa_C]
cd "$(dirname "$0")/.." || exit 1
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
GPU=${GPU:-1}
MODELS=${@:-uncompressed zeroshot qa_C}

run() {  # ckpt name data [extra args]
  local ckpt=$1 name=$2 data=$3; shift 3
  [ -f "$ckpt/qa_eval/$name.summary.json" ] && [ -z "$FORCE" ] && { echo "skip $ckpt $name"; return; }
  CUDA_VISIBLE_DEVICES=$GPU $PY scripts/qa_eval.py --ckpt "$ckpt" --data "$data" --name "$name" "$@" 2>&1 | grep -v Warning | tail -1
}

for m in $MODELS; do
  case $m in
    uncompressed) ckpt=$M/uncompressed; extra=(--uncompressed Qwen/Qwen3.5-4B) ;;
    zeroshot)     ckpt=$M/recon/step-1400; extra=() ;;
    qa_C)         ckpt=$M/qa_C_from1400/final; extra=() ;;
  esac
  run $ckpt qca_test data/processed/pisco_qca_test1000.jsonl "${extra[@]}"
  run $ckpt swap_sub data/processed/qca_swap_test1000.jsonl "${extra[@]}"
  run $ckpt swap_org data/processed/qca_swap_test1000.jsonl --field org_context "${extra[@]}"
done
echo "[$(date '+%F %T')] qa tests done"
