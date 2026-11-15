"""QA probe: answer each question from the compressed passage (or from the raw passage) and check the gold answer.

metrics (src/metrics.py, as in PISCO/OSCAR):
  match     : a gold answer appears in the prediction (main)
  exact     : prediction equals a gold answer after normalization
  f1        : best SQuAD token F1 over the gold answers (credits short answers such as "1969" for "30 January 1969")
  org_leak  : (substituted passages only) the ORIGINAL answer, which is not in the passage, appears in the prediction
qca_swap rows: --field context (= substituted passage, gold = sub_answers) or --field org_context (original passage).

usage (ragtrain env):
  python scripts/qa_eval.py --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_C_from1400/final --data data/processed/pisco_qca_test1000.jsonl --name qca_test
  python scripts/qa_eval.py --ckpt <ckpt> --data data/processed/qca_swap_test1000.jsonl --name swap_sub
  python scripts/qa_eval.py --ckpt <ckpt> --data data/processed/qca_swap_test1000.jsonl --name swap_org --field org_context
  zero-shot (recon-only compressor, original generator): --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400
  no compression (upper bound): --uncompressed Qwen/Qwen3.5-4B --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/uncompressed
out: <ckpt>/qa_eval/<name>.jsonl (per question) and <name>.summary.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from recon_eval import gold
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1
from src.metrics import exact_match, match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--all_answers", action="store_true", help="score against every gold answer (default: the one in the passage)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="context", help="passage field to use (e.g. org_context)")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--multi_doc", action="store_true", help="read every passage of row[\"contexts\"] (one block each)")
    ap.add_argument("--uncompressed", default=None, metavar="BACKBONE",
                    help="no compression: the untouched backbone reads the passage text; results go to --ckpt")
    ap.add_argument("--mem_dir", default=None,
                    help="read precomputed (refined) vectors of this data file (scripts/refine_dump.py) instead of compressing")
    ap.add_argument("--n_mem", type=int, default=None, help="pool models: number of vectors per passage; nested <MEM> models: read the first n_mem vectors")
    args = ap.parse_args()

    with open(args.data) as f:
        items = [{**r, "context": r[args.field]} for r in map(json.loads, f)]
    for x in items:  # counterfactual rows: the prompt builder needs "answers" (= the answers of this passage)
        if "sub_answers" in x:
            x["answers"] = gold(x, args.field)[0]
    model = (CompressRAG(args.uncompressed, compress=False) if args.uncompressed else CompressRAG.load(args.ckpt, **({'n_mem': args.n_mem} if args.n_mem else {}))).cuda().eval()
    mem_store = None
    if args.mem_dir:
        from refine_dump import load_mem
        mem_store = load_mem(args.mem_dir)
    collate = Collator(model, "qa", for_generation=True, mem_store=mem_store, multi_doc=args.multi_doc)
    preds = []
    for i in range(0, len(items), args.batch_size):
        batch = {k: v.cuda() for k, v in collate(items[i:i + args.batch_size]).items()}
        with torch.no_grad():
            preds += model.generate(**batch, max_new_tokens=args.max_new_tokens)

    per = defaultdict(list)
    out_dir = os.path.join(args.ckpt, "qa_eval")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for x, p in zip(items, preds):
            keep, avoid = gold(x, args.field)
            if args.all_answers and "sub_answers" not in x and "answers" in x:
                keep = list(x["answers"])  # multi-answer benchmarks (BERGEN): any gold answer counts
            if "sub_answers" not in x:
                keep = x["answers"]  # any gold alias counts for QA (the reconstruction probe keeps only the one in the passage)
            m = {"match": float(match(p, keep)), "exact": float(exact_match(p, keep)), "f1": max(token_f1(p, a) for a in keep)}
            if avoid:
                m["org_leak"] = float(match(p, avoid))
            for k, v in m.items():
                per[k].append(v)
                per[f"{k}:{x.get('source')}"].append(v)
            f.write(json.dumps({"id": x.get("id"), "source": x.get("source"), "question": x["question"], "pred": p,
                                "gold": keep, **m}, ensure_ascii=False) + "\n")

    summary = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in per.items()}
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "data": args.data, "field": args.field, "mem_dir": args.mem_dir, "n": len(items),
                   "metrics": summary}, f, indent=2)
    print(f"{args.name} ({len(items)} questions, {args.ckpt}): " +
          "  ".join(f"{k}={summary[k]['mean']:.3f}" for k in ("match", "f1", "exact", "org_leak") if k in summary))


if __name__ == "__main__":
    main()
