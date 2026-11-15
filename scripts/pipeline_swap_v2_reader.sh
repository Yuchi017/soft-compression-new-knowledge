#!/bin/bash
# Which generator to refine against, on swap v2: refinement through the original generator vs through the QA-trained
# reader itself, for my_own / pisco_like (plain QA training, reader = QA LoRA) and their + recon-loss versions.
# swap2_sub first, then swap2_org. Runs next to the Llama-3.2-3B recon training on GPU 1.
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES=1 HF_HUB_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
PY=${PY_TRAIN:-python}
M=ckpt/Qwen3.5-4B_Qwen3.5-4B
S=data/processed/qca_swap_v2_test1000.jsonl
log() { echo "[$(date '+%F %T')] $*"; }
fld() { [ $1 = swap2_org ] && echo org_context || echo context; }
qa() {  # ckpt name set [mem_dir]
  [ -f $1/qa_eval/$2.summary.json ] && { echo "skip $1 $2"; return; }
  $PY scripts/qa_eval.py --ckpt $1 --name $2 --data $S --field $(fld $3) ${4:+--mem_dir $4} 2>&1 | grep -v Warning | tail -1
}
ref() {  # ckpt out set [extra]
  [ -f $1/$2/meta.json ] || $PY scripts/refine_dump.py --ckpt $1 --data $S --field $(fld $3) --steps 10 --batch_size 4 \
    --shard_size 1000 --check 0 --out $1/$2 "${@:4}" 2>&1 | grep -E "Error"
}
C=$M/qa_C_distill_from1400/final; D=$M/qa_D_distill_from1400/final
CR=$M/qa_C_distill_recon1_from1400/final; DR=$M/qa_D_distill_recon1_from1400/final
while kill -0 3872554 2>/dev/null; do sleep 20; done
for t in swap2_sub swap2_org; do
  log "$t: refine through the reader itself"
  ref $C refined_k10_qalora/$t $t;  qa $C ${t}_refk10_qalora $t $C/refined_k10_qalora/$t
  ref $D refined_k10_qalora/$t $t;  qa $D ${t}_refk10_qalora $t $D/refined_k10_qalora/$t
  log "$t: my_own + recon loss"
  qa $CR $t $t
  qa $CR ${t}_refk10 $t $M/recon/step-1400/refined_k10/$t
  ref $CR refined_k10_own/$t $t;    qa $CR ${t}_refk10_own $t $CR/refined_k10_own/$t
  log "$t: pisco_like + recon loss"
  qa $DR $t $t
  ref $DR refined_k10/$t $t --original_generator; qa $DR ${t}_refk10 $t $DR/refined_k10/$t
  ref $DR refined_k10_own/$t $t;    qa $DR ${t}_refk10_own $t $DR/refined_k10_own/$t
done
log done
