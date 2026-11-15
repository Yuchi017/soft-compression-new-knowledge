#!/bin/bash
# Reconstruction tests on the fixed 1000-item test files: qca (pisco_qca_test1000), finefineweb
# (finefineweb_test1000), and our own NER-typed answer swaps (qca_swap_test1000, substituted + original);
# optional: random-entity swaps of qca / finefineweb (entswap_{qca,ff}_{sub,org}, scripts/build_entity_swap.py).
# At most P checkpoints run in parallel on one GPU (~14 GB each). Per-checkpoint log: logs/recon_tests[TAG]_<n>.log
# Tests whose <ckpt>/recon_eval/<test>.summary.json exists are skipped (FORCE=1 reruns them).
# usage: GPU=2 [P=3] [TAG=_x] [FORCE=1] [TESTS="swap_sub swap_org"] scripts/run_recon_tests.sh <ckpt> [<ckpt> ...]
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-2}
PY=${PY_TRAIN:-python}
TESTS=${TESTS:-"qca_test finefineweb_test swap_sub swap_org"}
D=data/processed

eval_one() {
  local ck=$1
  for t in $TESTS; do
    [ -f $ck/recon_eval/$t.summary.json ] && [ -z "$FORCE" ] && { echo "skip $t (exists)"; continue; }
    case $t in
      qca_test)         $PY scripts/recon_eval.py --ckpt $ck --data $D/pisco_qca_test1000.jsonl --name qca_test ;;
      finefineweb_test) $PY scripts/recon_eval.py --ckpt $ck --data $D/finefineweb_test1000.jsonl --name finefineweb_test ;;
      swap_sub)         $PY scripts/recon_eval.py --ckpt $ck --data $D/qca_swap_test1000.jsonl --name swap_sub ;;
      swap_org)         $PY scripts/recon_eval.py --ckpt $ck --data $D/qca_swap_test1000.jsonl --name swap_org --field org_context ;;
      entswap_qca_sub)  $PY scripts/recon_eval.py --ckpt $ck --data $D/qca_entswap_test1000.jsonl --name entswap_qca_sub ;;
      entswap_qca_org)  $PY scripts/recon_eval.py --ckpt $ck --data $D/qca_entswap_test1000.jsonl --name entswap_qca_org --field org_context ;;
      entswap_ff_sub)   $PY scripts/recon_eval.py --ckpt $ck --data $D/finefineweb_entswap_test1000.jsonl --name entswap_ff_sub ;;
      entswap_ff_org)   $PY scripts/recon_eval.py --ckpt $ck --data $D/finefineweb_entswap_test1000.jsonl --name entswap_ff_org --field org_context ;;
    esac
  done
}

echo "[$(date '+%F %T')] start ($TESTS): $*"
i=0
for ck in "$@"; do
  while [ $(jobs -rp | wc -l) -ge ${P:-3} ]; do wait -n; done
  eval_one $ck > logs/recon_tests${TAG}_$i.log 2>&1 &
  i=$((i + 1))
done
wait
grep -hE "passages|per type" logs/recon_tests${TAG}_*.log
$PY scripts/summarize_recon.py "$@"
echo "[$(date '+%F %T')] done"
