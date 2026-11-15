"""Reconstruction probe: rewrite passages from their compressed vectors and compare with the originals.

metrics (src/compress/recon_metrics.py): token F1; entity recall (spaCy NER, whole-entity match) overall,
name-like, number-like and per NER type. For QA data also:
  answer_kept : the gold answer of this passage appears in the rewrite
  org_leak    : (substituted passages only) the ORIGINAL answer, which is not in the passage, appears in the rewrite

usage (ragtrain env):
  python scripts/recon_eval.py --ckpt <ckpt> --data data/processed/finefineweb_test.jsonl --name finefineweb_test
  python scripts/recon_eval.py --ckpt <ckpt> --data data/processed/nq_swap_test.jsonl --name nq_swap_sub   # substituted
  python scripts/recon_eval.py --ckpt <ckpt> --data data/processed/nq_swap_test.jsonl --name nq_swap_org --field org_context
  no compression (upper bound / generator bias):
  python scripts/recon_eval.py --uncompressed Qwen/Qwen3.5-4B --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/uncompressed --data ... --name qca_test
  probe (keep <MEM> slots 0,1; the others replaced by their mean over 200 qca val passages):
  python scripts/recon_eval.py --ckpt <ckpt> --data data/processed/pisco_qca_test1000.jsonl --n 300 --mem_keep 0,1 --name probe_qca_keep0-1
  refined vectors (scripts/refine_dump.py): --mem_dir <ckpt>/refined_k10/qca_test --name qca_test_refk10
out: <ckpt>/recon_eval/<name>.jsonl (per passage) and <name>.summary.json
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import Collator, target_answer
from src.compress.model import CompressRAG
from src.compress.recon_metrics import NAME_TYPES, NUMBER_TYPES, entity_hits, recall, token_f1
from src.metrics import contains


def gold(row, field):
    """(answers that should survive, answers that must NOT appear) for this passage."""
    if "sub_answers" in row:  # counterfactual rows
        return (row["org_answers"], []) if field == "org_context" else (row["sub_answers"], row["org_answers"])
    if "answers" in row:
        return [target_answer(row)], []
    return [], []


def mem_mean(model, collate, ckpt, batch_size, n=200):
    """Per-slot mean of the compressed vectors over the first n qca val passages (cached in <ckpt>/mem_mean.pt)."""
    path = os.path.join(ckpt, "mem_mean.pt")
    if not os.path.exists(path):
        with open(os.path.join(ROOT, "data", "processed", "pisco_qca_val.jsonl")) as f:
            rows = [json.loads(l) for _, l in zip(range(n), f)]
        mems = []
        for i in range(0, n, batch_size):
            b = collate(rows[i:i + batch_size])
            with torch.no_grad():
                mems.append(model.compress(b["comp_ids"].cuda(), b["comp_mask"].cuda()).float())
        torch.save(torch.cat(mems).mean(0).cpu(), path)
    return torch.load(path).cuda()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="context", help="passage field to compress (e.g. org_context)")
    ap.add_argument("--n", type=int, default=None, help="random subset")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--uncompressed", default=None, metavar="BACKBONE",
                    help="no compression: the untouched backbone reads the passage text; results go to --ckpt")
    ap.add_argument("--mem_keep", default=None,
                    help="probe: comma-separated <MEM> slots (0-based) to keep; the others get their mean vector")
    ap.add_argument("--original_generator", action="store_true",
                    help="rewrite with the decoder LoRA switched off (needed when it was trained, e.g. setup D): "
                         "measures what the vectors hold for the original generator")
    ap.add_argument("--mem_dir", default=None,
                    help="read precomputed (refined) vectors of this data file (scripts/refine_dump.py) instead of compressing")
    args = ap.parse_args()
    if args.mem_keep is not None:
        args.mem_keep = [int(i) for i in args.mem_keep.split(",") if i != ""]

    with open(args.data) as f:
        rows = [json.loads(l) for l in f]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    items = [{**r, "context": r[args.field]} for r in rows]

    if args.uncompressed:  # the frozen generator reads the passage itself (fresh LoRA = identity), upper bound
        model = CompressRAG(args.uncompressed, compress=False).cuda().eval()
    else:
        model = CompressRAG.load(args.ckpt).cuda().eval()
    mem_store = None
    if args.mem_dir:
        from refine_dump import load_mem
        mem_store = load_mem(args.mem_dir)
    collate = Collator(model, "recon", for_generation=True, mem_store=mem_store)
    if args.mem_keep is not None:
        mean = mem_mean(model, collate, args.ckpt, args.batch_size)
        drop = [i for i in range(model.n_mem) if i not in args.mem_keep]
        compress = model.compress

        def ablated(ids, mask):
            mem = compress(ids, mask)
            mem[:, drop] = mean[drop].to(mem.dtype)
            return mem
        model.compress = ablated
    preds = []
    for i in range(0, len(items), args.batch_size):
        batch = {k: v.cuda() for k, v in collate(items[i:i + args.batch_size]).items()}
        with torch.no_grad():
            if args.original_generator:
                mem = batch.pop("mem") if "mem" in batch else model.compress(batch.pop("comp_ids"), batch.pop("comp_mask"))
                with model.model.disable_adapter():
                    preds += model.generate(**batch, mem=mem, max_new_tokens=220)
            else:
                preds += model.generate(**batch, max_new_tokens=220)

    hits = entity_hits([x["context"] for x in items], preds)
    per = defaultdict(list)
    out_dir = os.path.join(args.ckpt, "recon_eval")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for x, p, h in zip(items, preds, hits):
            keep, avoid = gold(x, args.field)
            m = {"token_f1": token_f1(p, x["context"]), "entity_recall": recall(h),
                 "name_recall": recall(h, NAME_TYPES), "number_recall": recall(h, NUMBER_TYPES)}
            if keep:
                m["answer_kept"] = float(any(contains(p, a) for a in keep))
            if avoid:
                m["org_leak"] = float(any(contains(p, a) for a in avoid))
            for k, v in m.items():
                if v is not None:
                    per[k].append(v)
            for lab, k in h:
                per[f"type:{lab}"].append(float(k))
            f.write(json.dumps({"id": x.get("id"), "group": x.get("domain", x.get("source")), "context": x["context"],
                                "rewrite": p, **m, "entities": h}, ensure_ascii=False) + "\n")

    summary = {k: {"mean": sum(v) / len(v), "n": len(v)} for k, v in per.items()}
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({"ckpt": args.ckpt, "data": args.data, "field": args.field, "mem_dir": args.mem_dir, "original_generator": args.original_generator, "mem_keep": args.mem_keep, "n_passages": len(items),
                   "metrics": summary}, f, indent=2)
    main_keys = ["token_f1", "entity_recall", "name_recall", "number_recall", "answer_kept", "org_leak"]
    print(f"{args.name} ({len(items)} passages, {args.ckpt}): " +
          "  ".join(f"{k}={summary[k]['mean']:.3f}" for k in main_keys if k in summary))
    print("   per type: " + "  ".join(f"{k[5:]}={v['mean']:.2f}(n={v['n']})" for k, v in
                                     sorted(summary.items(), key=lambda kv: -kv[1]["n"]) if k.startswith("type:")))


if __name__ == "__main__":
    main()
