"""Controls for refinement: is the QA gain caused by the passage's content, or by any small move of the vectors?

  random : v + |delta| * random unit direction, per vector (delta = refined - v, from an existing refine_dump store):
           same size of move as refinement, no content
  wrong  : refinement as in refine_dump.py (same K, lr, generator), but the reconstruction target is ANOTHER passage
           (row i is compressed from passage i and refined to rewrite passage (i + n/2) mod n, a different text)

usage (ragtrain env):
  python scripts/refine_controls.py --mode random --ckpt <ckpt> --data <test> --ref_dir <refined_k10 store> --out <dir>
  python scripts/refine_controls.py --mode wrong  --ckpt <ckpt> --data <test> --original_generator --out <dir>
out: refine_dump format (<out>/shard_00000.pt, <out>/meta.json), read by qa_eval.py --mem_dir
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from refine_dump import load_mem, refine
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["random", "wrong"], required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--ref_dir", default=None, help="random: refined store whose move sizes are copied")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--original_generator", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_rows(args.data)
    n = len(rows)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    collate = Collator(model, "recon")
    g = torch.Generator().manual_seed(args.seed)
    store = load_mem(args.ref_dir) if args.mode == "random" else None
    if args.mode == "wrong":
        target = [rows[(i + n // 2) % n] for i in range(n)]
        assert all(t["context"] != r["context"] for t, r in zip(target, rows))

    mems = []
    for i in range(0, n, args.batch_size):
        part = rows[i:i + args.batch_size]
        b = {k: v.cuda() for k, v in collate(part).items()}
        if args.mode == "random":
            with torch.no_grad():
                v = model.compress(b["comp_ids"], b["comp_mask"]).to(torch.bfloat16).float().cpu()
            d = torch.stack([store[r["id"]] for r in part]).float() - v
            u = torch.nn.functional.normalize(torch.randn(v.shape, generator=g), dim=-1)
            mems.append((v + d.norm(dim=-1, keepdim=True) * u).to(torch.bfloat16))
        else:
            t = {k: v.cuda() for k, v in collate(target[i:i + args.batch_size]).items()}
            batch = {"comp_ids": b["comp_ids"], "comp_mask": b["comp_mask"],
                     "dec_ids": t["dec_ids"], "dec_mask": t["dec_mask"], "labels": t["labels"]}
            mem, _ = refine(model, batch, args.steps, args.lr, args.original_generator)
            mems.append(mem.to(torch.bfloat16).cpu())
    os.makedirs(args.out, exist_ok=True)
    torch.save({"ids": [r["id"] for r in rows], "mem": torch.cat(mems), "loss": []},
               os.path.join(args.out, "shard_00000.pt"))
    json.dump({**vars(args), "n_rows": n}, open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"{args.mode}: stored {n} -> {args.out}")


if __name__ == "__main__":
    main()
