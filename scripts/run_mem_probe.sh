#!/bin/bash
# <MEM> slot probe on one checkpoint: keep the first k slots / drop one slot / keep one slot (dropped slots get their
# mean vector), on 300 qca and 300 finefineweb test passages; no training, generator untouched.
# Results: <ckpt>/recon_eval/probe_<data>_keep<slots>.{jsonl,summary.json}. Log: logs/mem_probe_<n>.log
# usage: GPU=2 [P=3] scripts/run_mem_probe.sh <ckpt>
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=${GPU:-2}
PY=${PY_TRAIN:-python}
CK=$1
D=data/processed
SETS="0 0,1 0,1,2,3 0,1,2,3,4,5 0,1,2,3,4,5,6,7"             # first k (k = 8 is the unablated reference)
for i in 0 1 2 3 4 5 6 7; do
  SETS="$SETS $(seq -s, 0 7 | tr , '\n' | grep -vx $i | paste -sd,)"   # drop slot i
  [ $i -gt 0 ] && SETS="$SETS $i"                                     # keep only slot i (slot 0 is in "first k")
done
SETS="$SETS none"                                                      # all slots at their mean: no passage information

$PY scripts/recon_eval.py --ckpt $CK --data $D/pisco_qca_val.jsonl --n 1 --mem_keep 0 --name _mean_init > /dev/null 2>&1
rm -f $CK/recon_eval/_mean_init.*
run() {
  local keep=$1 tag=${1//,/-}
  [ "$keep" = none ] && keep=""
  for data in qca:pisco_qca_test1000 ff:finefineweb_test1000; do
    $PY scripts/recon_eval.py --ckpt $CK --data $D/${data#*:}.jsonl --n 300 --mem_keep "$keep" --name probe_${data%%:*}_keep$tag
  done
}
echo "[$(date '+%F %T')] start $CK"
i=0
for s in $SETS; do
  while [ $(jobs -rp | wc -l) -ge ${P:-3} ]; do wait -n; done
  run $s > logs/mem_probe_$i.log 2>&1 &
  i=$((i + 1))
done
wait
grep -h "^probe" logs/mem_probe_*.log | sort
echo "[$(date '+%F %T')] done"
