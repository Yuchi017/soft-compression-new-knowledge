#!/bin/bash
# After the running tests: train the 24-<MEM> reconstruction model from scratch (same data / schedule as recon,
# only n_mem changes; generator frozen), then the <MEM> slot probe on recon/step-1400, then the fixed tests and the
# error analysis on the 24-<MEM> model. Progress: logs/pipeline_mem24.log
cd "$(dirname "$0")/.."
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
PY=${PY_TRAIN:-python}
until grep -q "\] done" logs/recon_tests_entswap.log && grep -q "\] done" logs/uncompressed.log; do sleep 60; done
echo "[$(date '+%F %T')] train recon_mem24"
PYTHONUNBUFFERED=1 CUDA_VISIBLE_DEVICES=2 $PY scripts/train.py --stage recon --backbone Qwen/Qwen3.5-4B --n_mem 24 \
  --save_steps 175 --eval_steps 175 --out $M/recon_mem24 > logs/Qwen3.5-4B_Qwen3.5-4B_recon_mem24.log 2>&1
echo "[$(date '+%F %T')] mem probe (recon/step-1400)"
GPU=2 P=3 scripts/run_mem_probe.sh $M/recon/step-1400 > logs/mem_probe.log 2>&1
echo "[$(date '+%F %T')] tests (recon_mem24/final)"
TAG=_mem24 GPU=2 P=1 TESTS="qca_test finefineweb_test" scripts/run_recon_tests.sh $M/recon_mem24/final > logs/recon_tests_mem24.log 2>&1
for t in qca_test finefineweb_test; do
  $PY scripts/recon_errors.py --test $t --tag _mem24 $M/recon/step-1400 $M/recon_mem24/final > logs/recon_errors_mem24_$t.log 2>&1
done
echo "[$(date '+%F %T')] done"
