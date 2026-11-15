"""Refinement with the start vectors of one checkpoint and the generator of another.

start: --start_ckpt's compressor output (e.g. pisco_like / setup D, whose compressor QA training moved);
loss : reconstruction through --gen_ckpt's decoder, adapter on (e.g. my_own / setup C, whose decoder LoRA is
       QA-trained on the step-1400 compressor's vectors); otherwise as refine_dump.py (Adam, K steps, all frozen).
Asks whether a QA-trained generator that never saw the start vectors' distribution still gives a useful signal.

usage (ragtrain env):
  python scripts/refine_cross.py --start_ckpt <D final> --gen_ckpt <C final> --data <test> --out <dir>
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
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1


def load(ckpt):
    model = CompressRAG.load(ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start_ckpt", required=True)
    ap.add_argument("--gen_ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data)]
    model = load(args.start_ckpt)
    collate = Collator(model, "recon")
    starts = []
    with torch.no_grad():
        for i in range(0, len(rows), args.batch_size):
            b = {k: v.cuda() for k, v in collate(rows[i:i + args.batch_size]).items()}
            starts.append(model.compress(b["comp_ids"], b["comp_mask"]).float().cpu())
    del model
    torch.cuda.empty_cache()

    model = load(args.gen_ckpt)
    model._use("decoder")
    collate = Collator(model, "recon")
    mems, losses = [], []
    for j, i in enumerate(range(0, len(rows), args.batch_size)):
        b = {k: v.cuda() for k, v in collate(rows[i:i + args.batch_size]).items()}
        mem = starts[j].cuda().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        for _ in range(args.steps):
            loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem.to(torch.bfloat16)),
                               attention_mask=b["dec_mask"], labels=b["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        mems.append(mem.detach().to(torch.bfloat16).cpu())
        losses.append(loss.item())
    os.makedirs(args.out, exist_ok=True)
    mem_all = torch.cat(mems)
    torch.save({"ids": [r["id"] for r in rows], "mem": mem_all, "loss": losses},
               os.path.join(args.out, "shard_00000.pt"))

    meta = {**vars(args), "n_rows": len(rows)}
    if args.check:  # rewrite through the refining generator, before (start) and after refinement
        gen = Collator(model, "recon", for_generation=True)
        sample, start_all = rows[:args.check], torch.cat(starts).to(torch.bfloat16)
        for key, src in [("start", start_all), ("refined", mem_all)]:
            preds = []
            with torch.no_grad():
                for i in range(0, len(sample), args.batch_size):
                    b = {k: v.cuda() for k, v in gen(sample[i:i + args.batch_size]).items()}
                    preds += model.generate(b["dec_ids"], b["dec_mask"], mem=src[i:i + args.batch_size].cuda(),
                                            max_new_tokens=220)
            meta[f"check_f1_{key}"] = sum(token_f1(p, r["context"]) for p, r in zip(preds, sample)) / len(sample)
        print(f"check on {len(sample)} (gen_ckpt rewrites): token F1 start {meta['check_f1_start']:.4f}  "
              f"refined {meta['check_f1_refined']:.4f}")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"stored {len(rows)} -> {args.out}")


if __name__ == "__main__":
    main()
