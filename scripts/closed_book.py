"""Closed-book probe: the untouched backbone answers each question WITHOUT any passage. Used to split the test sets
into "answerable from parametric memory" vs "needs the passage" (scripts/qa_eval.py results are then re-scored on
the second part). Gold answers and metrics exactly as in scripts/qa_eval.py (recon_eval.gold, src.metrics).
The QA system prompt asks to extract from documents, so here a neutral one is used: same brevity request, no background.

usage (ragtrain env):
  python scripts/closed_book.py --data data/processed/pisco_qca_test1000.jsonl --name qca_test
  python scripts/closed_book.py --data data/processed/qca_swap_test1000.jsonl --name swap_sub
  python scripts/closed_book.py --data data/processed/qca_swap_test1000.jsonl --name swap_org --field org_context
out: ckpt/<backbone>_<backbone>/closed_book/qa_eval/<name>.jsonl (per question) and <name>.summary.json
"""
import argparse
import json
import os
import sys
from collections import defaultdict

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from recon_eval import gold
from src.compress.data import TEMPLATE_KW
from src.metrics import exact_match, match

SYSTEM = "You are a helpful assistant. Answer the question as briefly as possible."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--all_answers", action="store_true", help="score against every gold answer (default: the one in the passage)")
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="context", help="only selects the gold answers (org_context -> org_answers)")
    ap.add_argument("--backbone", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=32)
    args = ap.parse_args()

    with open(args.data) as f:
        items = [{**r, "context": r[args.field]} for r in map(json.loads, f)]
    for x in items:  # same gold as scripts/qa_eval.py
        if "sub_answers" in x:
            x["answers"] = gold(x, args.field)[0]
    tok = AutoTokenizer.from_pretrained(args.backbone, padding_side="left")
    model = AutoModelForCausalLM.from_pretrained(args.backbone, dtype=torch.bfloat16).cuda().eval()
    preds = []
    for i in range(0, len(items), args.batch_size):
        chunk = items[i:i + args.batch_size]
        ids = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                        {"role": "user", "content": f"Question: {r['question']}"}],
                                       add_generation_prompt=True, **TEMPLATE_KW) for r in chunk]
        n = max(map(len, ids))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        input_ids = torch.tensor([[pad] * (n - len(s)) + s for s in ids]).cuda()
        mask = torch.tensor([[0] * (n - len(s)) + [1] * len(s) for s in ids]).cuda()
        with torch.no_grad():
            out = model.generate(input_ids=input_ids, attention_mask=mask, max_new_tokens=args.max_new_tokens,
                                 do_sample=False, pad_token_id=pad)
        preds += [s.strip() for s in tok.batch_decode(out[:, n:], skip_special_tokens=True)]

    out_dir = os.path.join(ROOT, "ckpt", f"{args.backbone.split('/')[-1]}_{args.backbone.split('/')[-1]}", "closed_book", "qa_eval")
    os.makedirs(out_dir, exist_ok=True)
    per = defaultdict(list)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for x, p in zip(items, preds):
            keep, avoid = gold(x, args.field)
            if args.all_answers and "sub_answers" not in x and "answers" in x:
                keep = list(x["answers"])  # multi-answer benchmarks (BERGEN): any gold answer counts
            m = {"match": float(match(p, keep)), "exact": float(exact_match(p, keep))}
            if avoid:
                m["org_leak"] = float(match(p, avoid))
            for k, v in m.items():
                per[k].append(v)
            f.write(json.dumps({"id": x.get("id"), "question": x["question"], "pred": p, "gold": keep, **m},
                               ensure_ascii=False) + "\n")
    summary = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in per.items()}
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({**vars(args), "metrics": summary}, f, indent=2)
    print(f"{args.name} closed-book ({len(items)} questions): " + "  ".join(f"{k}={v['mean']:.3f}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
