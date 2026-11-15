"""Refinement cost curve: one run to max(K), storing the vectors after each K in --ks (Adam's trajectory is
deterministic, so each snapshot equals a separate run with that K), plus per-K reconstruction loss, shift size,
seconds per passage and a rewrite check (token F1, answer kept) on the first --check passages.

usage (ragtrain env):
  python scripts/refine_ksweep.py --ckpt <recon/step-1400> --data <test, 200 rows> --ks 1,3,5,10,20,30,50,100 --out <dir>
out: <out>/k<K>/shard_00000.pt (refine_dump format, read by qa_eval.py --mem_dir), <out>/curve.json
"""
import argparse
import contextlib
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1
from src.metrics import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--answers", default="answers", help="gold answer field for the answer-kept check")
    ap.add_argument("--ks", default="1,3,5,10,20,30,50,100")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--check", type=int, default=100)
    ap.add_argument("--original_generator", action="store_true",
                    help="loss and rewrite check with the decoder LoRA off (for checkpoints whose decoder was QA-trained)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    ks = sorted(int(k) for k in args.ks.split(","))

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data)]
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    collate, gen = Collator(model, "recon"), Collator(model, "recon", for_generation=True)
    snaps = {k: [] for k in [0] + ks}
    loss_at = {k: [] for k in ks}
    shift_at = {k: [] for k in ks}
    t_total = 0.0
    for i in range(0, len(rows), args.batch_size):
        b = {k: v.cuda() for k, v in collate(rows[i:i + args.batch_size]).items()}
        with torch.no_grad():
            mem0 = model.compress(b["comp_ids"], b["comp_mask"]).float()
        snaps[0].append(mem0.to(torch.bfloat16).cpu())
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        model._use("decoder")
        torch.cuda.synchronize(); t0 = time.time()
        ctx = model.model.disable_adapter if args.original_generator else contextlib.nullcontext
        for step in range(1, ks[-1] + 1):
            with ctx():
                loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem.to(torch.bfloat16)),
                                   attention_mask=b["dec_mask"], labels=b["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in snaps:
                torch.cuda.synchronize(); t_total += time.time() - t0
                snaps[step].append(mem.detach().to(torch.bfloat16).cpu())
                loss_at[step].append(loss.item())
                shift_at[step].append(((mem.detach() - mem0).norm(dim=-1) / mem0.norm(dim=-1)).mean().item())
                t0 = time.time()
        print(f"{min(i + args.batch_size, len(rows))}/{len(rows)}", flush=True)

    ids = [r["id"] for r in rows]
    curve = {}
    sample = rows[:args.check]
    for k, parts in snaps.items():
        store = torch.cat(parts)
        os.makedirs(os.path.join(args.out, f"k{k}"), exist_ok=True)
        torch.save({"ids": ids, "mem": store, "loss": loss_at.get(k, [])},
                   os.path.join(args.out, f"k{k}", "shard_00000.pt"))
        preds = []
        with torch.no_grad(), (model.model.disable_adapter() if args.original_generator else contextlib.nullcontext()):
            for j in range(0, len(sample), args.batch_size):
                part = sample[j:j + args.batch_size]
                g = {kk: v.cuda() for kk, v in gen(part).items()}
                preds += model.generate(g["dec_ids"], g["dec_mask"], mem=store[j:j + len(part)].cuda(), max_new_tokens=220)
        curve[k] = {"rewrite_f1": sum(token_f1(p, r["context"]) for p, r in zip(preds, sample)) / len(sample),
                    "answer_kept": sum(float(match(p, r[args.answers])) for p, r in zip(preds, sample)) / len(sample),
                    "loss": sum(loss_at[k]) / len(loss_at[k]) if k in loss_at else None,
                    "shift": sum(shift_at[k]) / len(shift_at[k]) if k in shift_at else 0.0}
        print(f"K={k}: {curve[k]}", flush=True)
    sec_per_step = t_total / len(rows) / ks[-1]
    json.dump({**vars(args), "n_rows": len(rows), "sec_per_passage_per_step": sec_per_step, "curve": curve},
              open(os.path.join(args.out, "curve.json"), "w"), indent=2)
    print(f"seconds per passage per step: {sec_per_step:.4f}")


if __name__ == "__main__":
    main()
