# How Does Soft Context Compression Adapt to New Knowledge?

[![arXiv](https://img.shields.io/badge/arXiv-2612.00825-b31b1b.svg)](https://arxiv.org/abs/2612.00825)

Code and test sets for *How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of
Supervised Training* (Yu-Chi Lin, Pin-Zu Li, Keng-Chi Liu, Yun-Nung Chen).

- `src/compress/`: the compressor (LoRA on the backbone, `<MEM>` vectors, connector) and generator
- `scripts/`: data construction, training, test-time refinement, evaluation and analysis, as run for the paper
- `data/newinfo_testsets.zip`: the four test sets of new information we built (**Swap**, **Update**, **Fresh**,
  **Web QA**); see [`data/README.md`](data/README.md)

## Test sets

The archive is password-protected only to keep the test items out of web-crawled training data.
**Password: `newinfo-not-for-training`**. Please do not re-upload the unzipped files in plain text.

```bash
unzip -P newinfo-not-for-training data/newinfo_testsets.zip -d data/
python scripts/release_to_processed.py   # -> data/processed/*.jsonl, the files the scripts read
```

| set | items | new information | passages |
|---|---|---|---|
| Swap | 1,000 | knowledge conflict (answer entity substituted) | KILT Wikipedia (PISCO's data, our test split) |
| Update | 266 | real 2026 changes from Wikidata (coach, head of government, chair, officeholder, CEO) | 2026 English Wikipedia |
| Fresh | 914 | events of 2026 | Wikipedia articles created in 2026 |
| Web QA | 1,000 | new domain | FineFineWeb, held-out documents |

`Fresh` and `Update` can be renewed as the world changes with the same pipelines (below).

## Setup

```bash
pip install -r requirements.txt
```
Shell scripts call `${PY_TRAIN:-python}` (main environment) and `${PY_PISCO:-python}` (PISCO / xRAG / ICAE,
transformers 4.48); they were run on one GPU and set `CUDA_VISIBLE_DEVICES`, adjust as needed.
Checkpoints go to `ckpt/<compressor>_<generator>/`.

## Pipeline

Training data (PISCO's fine-tuning data, one answer-bearing passage per question):
```bash
python scripts/build_pisco_qca.py        # maxoul/pisco_finetuning_data -> data/processed/pisco_qca.jsonl
python scripts/answerability.py          # answerability filter (Qwen3.6-35B-A3B on vLLM)
python scripts/qa_teacher.py             # teacher answers of the backbone reading the raw passage
```

Training (Qwen/Qwen3.5-4B shown; Llama: `--backbone unsloth/Llama-3.2-3B-Instruct`):
```bash
# 1. reconstruction: compressor + connector learn to rewrite the passage through the frozen generator
python scripts/train.py --stage recon --backbone Qwen/Qwen3.5-4B --n_mem 8 --stop_at 1400 \
    --out ckpt/Qwen3.5-4B_Qwen3.5-4B/recon
# 2. QA (setup D = PISCO-like, B = ICAE-like, C = generator only), distilled from teacher answers
python scripts/train.py --stage qa --setup D --init ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400 --n_train 44800 \
    --max_steps 350 --answers data/processed/qa_teacher_Qwen3.5-4B_train44800_val500.jsonl \
    --out ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400
```

Test-time refinement (a few Adam steps on each passage's vectors with the original generator's reconstruction loss,
no labels, all weights frozen) and evaluation:
```bash
Q=ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final
python scripts/qa_eval.py --ckpt $Q --name swap2_sub --data data/processed/qca_swap_v2_test1000.jsonl
python scripts/refine_dump.py --ckpt $Q --data data/processed/qca_swap_v2_test1000.jsonl --steps 10 --lr 1e-2 \
    --original_generator --out $Q/refined_k10/swap2_sub
python scripts/qa_eval.py --ckpt $Q --name swap2_sub_refk10 --data data/processed/qca_swap_v2_test1000.jsonl \
    --mem_dir $Q/refined_k10/swap2_sub
```
Metric: *match*, a normalized gold answer contained in the prediction (`src/metrics.py`); `org_leak` on Swap and
Update is the rate at which the original / previous answer is predicted.

Test-set construction:

| set | scripts |
|---|---|
| Swap | `build_qca_swap_v2.py`, `judge_swap.py`; five passages: `build_swap5.py` |
| Update | `update_collect.py` (Wikidata SPARQL), `update_passages.py`, `gen_update.py`, `build_update.py` |
| Fresh | `fresh_collect.py` (Current events portal), `fresh_build.py`; five passages: `build_fresh5.py` |
| Web QA | `fetch_finefineweb.py`, `build_finefineweb_chunks.py`, `gen_webqa.py`, `judge_webqa.py`, `judge_standalone.py`; five passages: `build_webqa5.py` |
| release | `build_release.py` (archive), `release_to_processed.py` (back to the scripts' format) |

Published compressors: `pisco_qa.py`, `pisco_webqa5.py` (PISCO), `xrag_eval.py` (xRAG), `icae_eval.py` (ICAE).
Most other scripts are the analyses of the paper; each starts with a docstring giving its inputs, outputs and usage,
and the `pipeline_*.sh` files are the exact command sequences we ran.

## Citation

```bibtex
@article{lin2026softcompression,
  title   = {How Does Soft Context Compression Adapt to New Knowledge? Test-Time Refinement on Top of Supervised Training},
  author  = {Lin, Yu-Chi and Li, Pin-Zu and Liu, Keng-Chi and Chen, Yun-Nung},
  journal = {arXiv preprint arXiv:2612.00825},
  year    = {2026}
}
```
