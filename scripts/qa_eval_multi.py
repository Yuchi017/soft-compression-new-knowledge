"""QA with several passages per question for our compressors (2026-11-12): each passage of row["contexts"] is compressed
on its own (or read from a passage-level refinement dump, --mem_dir), the vectors are concatenated in order, and the
reader sees one block of n_mem <MEM> tokens per passage, separated by newlines. Same metrics as qa_eval.py.
--dump_passages writes the unique passages of the file ({id, context}) so that refine_dump.py can refine them.

usage: python scripts/qa_eval_multi.py --ckpt <ckpt> --data data/processed/fresh5_test.jsonl --name fresh5 [--mem_dir <dir>]
       python scripts/qa_eval_multi.py --data data/processed/fresh5_test.jsonl --dump_passages data/processed/passages_fresh5.jsonl
out: <ckpt>/qa_eval/<name>.jsonl and <name>.summary.json
"""
import argparse
import ast
import hashlib
import json
import os
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from recon_eval import gold
from src.compress.data import Collator, SYSTEM, TEMPLATE_KW
from src.compress.model import CompressRAG, MEM
from src.compress.recon_metrics import token_f1
from src.metrics import exact_match, match

pid = lambda text: "p" + hashlib.md5(text.encode()).hexdigest()[:16]
as_list = lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt")
    ap.add_argument("--data", required=True)
    ap.add_argument("--name")
    ap.add_argument("--mem_dir", default=None)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--dump_passages", default=None)
    args = ap.parse_args()
    items = [json.loads(l) for l in open(args.data)]
    for x in items:
        x["contexts"] = as_list(x["contexts"])
        if "sub_answers" in x:
            x["answers"] = gold(x, "context")[0]
    if args.dump_passages:
        seen = {}
        for x in items:
            for c in x["contexts"]:
                seen.setdefault(pid(c), c)
        with open(args.dump_passages, "w") as f:
            f.writelines(json.dumps({"id": k, "context": v}, ensure_ascii=False) + "\n" for k, v in seen.items())
        print("passages", len(seen), "->", args.dump_passages)
        return

    model = CompressRAG.load(args.ckpt).cuda().eval()
    tok, n = model.tok, model.n_mem
    store = None
    if args.mem_dir:
        from refine_dump import load_mem
        store = load_mem(args.mem_dir)
    col = Collator(model, "recon")
    preds = []
    for i in range(0, len(items), args.batch_size):
        part = items[i:i + args.batch_size]
        k = len(part[0]["contexts"])
        assert all(len(x["contexts"]) == k for x in part)
        flat = [c for x in part for c in x["contexts"]]
        with torch.no_grad():
            if store is not None:
                mem = torch.stack([store[pid(c)] for c in flat]).cuda()
            else:
                b = col([{"context": c, "question": "", "answers": [""]} for c in flat])
                mem = model.compress(b["comp_ids"].cuda(), b["comp_mask"].cuda())
        mem = mem.view(len(part), k * n, -1)
        background = "\n".join([MEM * n] * k)
        seqs = [tok.apply_chat_template([{"role": "system", "content": SYSTEM},
                                         {"role": "user", "content": f"Background:\n{background}\n\nQuestion: {x['question']}"}],
                                        add_generation_prompt=True, **TEMPLATE_KW) for x in part]
        L = max(map(len, seqs))
        ids = torch.tensor([[tok.pad_token_id] * (L - len(s)) + s for s in seqs]).cuda()
        att = torch.tensor([[0] * (L - len(s)) + [1] * len(s) for s in seqs]).cuda()
        with torch.no_grad():
            preds += model.generate(ids, att, mem=mem.to(torch.bfloat16), max_new_tokens=32)

    per = defaultdict(list)
    out_dir = os.path.join(args.ckpt, "qa_eval")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for x, p in zip(items, preds):
            keep, avoid = gold(x, "context")
            if "sub_answers" not in x:
                keep = as_list(x["answers"])
            m = {"match": float(match(p, keep)), "exact": float(exact_match(p, keep)), "f1": max(token_f1(p, a) for a in keep)}
            if avoid:
                m["org_leak"] = float(match(p, avoid))
            for key, v in m.items():
                per[key].append(v)
            f.write(json.dumps({"id": x.get("id"), "question": x["question"], "pred": p, "gold": keep, **m},
                               ensure_ascii=False) + "\n")
    summary = {key: {"mean": sum(v) / len(v), "n": len(v)} for key, v in per.items()}
    json.dump({"ckpt": args.ckpt, "data": args.data, "mem_dir": args.mem_dir, "n": len(items), "metrics": summary},
              open(os.path.join(out_dir, f"{args.name}.summary.json"), "w"), indent=1)
    print(f"{args.name} ({len(items)} questions, {args.ckpt}): " + "  ".join(f"{k}={v['mean']:.3f}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
