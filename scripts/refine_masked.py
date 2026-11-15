"""Refinement with the reconstruction loss restricted to part of the passage: does the QA gain come from entities?

As refine_dump.py (compressor start, Adam, K steps, the checkpoint's own decoder adapter, which in a recon checkpoint
is the original generator), but the loss covers only
  entity    : tokens overlapping a named entity or digit string (entity_spans, as in the error analysis)
  nonentity : all other passage tokens
  random    : as many randomly chosen passage tokens as the passage has entity tokens (seeded), a budget control
Adam normalizes the step size, so the three variants move the vectors by similar amounts.

usage (ragtrain env):
  python scripts/refine_masked.py --ckpt <recon/step-1400> --data <test> --part entity --out <dir>
  (QA checkpoints, e.g. Joint: add --original_generator to refine through the backbone with the decoder LoRA off)
out: refine_dump format (<out>/shard_00000.pt, <out>/meta.json), read by qa_eval.py --mem_dir
"""
import argparse
import contextlib
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG

ENT = 2.0  # marker weight for entity tokens in the collator's per-token weights


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--part", choices=["entity", "nonentity", "random"], required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--original_generator", action="store_true",
                    help="loss with the decoder LoRA off (for checkpoints whose decoder was QA-trained)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data)]
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    collate = Collator(model, "recon", entity_weight=ENT)
    rng = random.Random(args.seed)
    mems, losses, kept = [], [], []
    for i in range(0, len(rows), args.batch_size):
        b = {k: v.cuda() for k, v in collate(rows[i:i + args.batch_size]).items()}
        w, labels = b["weights"], b["labels"].clone()
        ent = w == ENT
        passage = (labels != -100) & (w > 0)
        if args.part == "entity":
            keep = ent
        elif args.part == "nonentity":
            keep = passage & ~ent
        else:
            keep = torch.zeros_like(ent)
            for j in range(len(labels)):
                cand = passage[j].nonzero().flatten().tolist()
                for t in rng.sample(cand, min(int(ent[j].sum()), len(cand))):
                    keep[j, t] = True
        labels[~keep] = -100
        kept.append(keep.sum(1).float() / passage.sum(1).clamp(min=1))
        with torch.no_grad():
            mem0 = model.compress(b["comp_ids"], b["comp_mask"]).float()
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        model._use("decoder")
        ctx = model.model.disable_adapter if args.original_generator else contextlib.nullcontext
        for _ in range(args.steps):
            with ctx():
                loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem.to(torch.bfloat16)),
                                   attention_mask=b["dec_mask"], labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        mems.append(mem.detach().to(torch.bfloat16).cpu())
        losses.append(loss.item())
    os.makedirs(args.out, exist_ok=True)
    torch.save({"ids": [r["id"] for r in rows], "mem": torch.cat(mems), "loss": losses},
               os.path.join(args.out, "shard_00000.pt"))
    frac = torch.cat(kept).mean().item()
    json.dump({**vars(args), "n_rows": len(rows), "supervised_token_fraction": frac},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print(f"{args.part}: stored {len(rows)} -> {args.out}; supervised fraction of passage tokens {frac:.3f}")


if __name__ == "__main__":
    main()
