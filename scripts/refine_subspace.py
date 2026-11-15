"""E4-a of the anisotropy study (2026-11-11): which directions carry refinement's gain?

Same refinement as refine_dump.py (PISCO-like start, K Adam steps on the original generator's reconstruction loss),
but after every step the shift z - z0 is projected, per slot, onto
  in   : the top-k principal directions of the compressor's passage-specific variation (slot-centred outputs on
         Wiki training passages, from scripts/vec_probe.py's train_vectors.pt)
  out  : the orthogonal complement of that subspace
  rand : a random k-dim subspace (control for "in": same dimension, no relation to the data)
Writes refine_dump-format shards, so scripts/qa_eval.py reads them with --mem_dir.

usage: CUDA_VISIBLE_DEVICES=1 python scripts/refine_subspace.py --mode in --k 256 --data data/processed/qca_swap_v2_test1000.jsonl \
           --out ckpt/.../qa_D_distill_from1400/final/refined_k10_sub_in256/swap2_sub
"""
import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def basis(train_vectors, k, mode, seed=0):
    """Per-slot orthonormal basis [S, d, k] of the subspace the shift is projected on (complement handled by caller)."""
    V = train_vectors.float()                                     # [n, S, d]
    S, d = V.shape[1], V.shape[2]
    if mode == "rand":
        g = torch.Generator().manual_seed(seed)
        return torch.stack([torch.linalg.qr(torch.randn(d, k, generator=g))[0] for _ in range(S)]), None
    Bs, var = [], []
    for s in range(S):
        C = V[:, s] - V[:, s].mean(0)
        _, sv, Vh = torch.linalg.svd(C, full_matrices=False)
        Bs.append(Vh[:k].T)
        var.append(((sv[:k] ** 2).sum() / (sv ** 2).sum()).item())
    return torch.stack(Bs), sum(var) / S


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final")
    ap.add_argument("--train_vectors", default="results/vec_probe/train_vectors.pt")
    ap.add_argument("--vec_key", default="pisco")
    ap.add_argument("--mode", choices=["in", "out", "rand"], required=True)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--data", required=True)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(os.path.join(args.out, "meta.json")):
        print("done already:", args.out)
        return

    B, var = basis(torch.load(args.train_vectors)[args.vec_key], args.k, "rand" if args.mode == "rand" else "pca")
    B = B.cuda()                                                  # [S, d, k]
    proj = lambda D: torch.einsum("bsd,sdk,sek->bse", D, B, B)    # projection of D onto span(B), per slot
    keep = (lambda D: D - proj(D)) if args.mode == "out" else proj

    rows = load_rows(args.data, None, 0)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    col = Collator(model, "recon")
    mems, kept_share, t0 = [], [], time.time()
    for i in range(0, len(rows), args.batch_size):
        b = {k: v.cuda() for k, v in col(rows[i:i + args.batch_size]).items()}
        with torch.no_grad():
            z0 = model.compress(b["comp_ids"], b["comp_mask"]).float()
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=args.lr)
        model._use("decoder")
        for _ in range(args.steps):
            with model.model.disable_adapter():                   # original generator
                loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], z.to(torch.bfloat16)),
                                   attention_mask=b["dec_mask"], labels=b["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            with torch.no_grad():
                z.copy_(z0 + keep(z - z0))
        mems.append(z.detach().to(torch.bfloat16).cpu())
        if i % 160 == 0:
            print(f"{i + len(b['comp_ids'])}/{len(rows)} loss {loss.item():.3f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(args.out, exist_ok=True)
    torch.save({"ids": [r["id"] for r in rows], "mem": torch.cat(mems), "loss": []}, os.path.join(args.out, "shard_00000.pt"))
    json.dump(vars(args) | {"n_rows": len(rows), "basis_variance_share": var, "sec": time.time() - t0},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    print("basis variance share", var, "->", args.out)


if __name__ == "__main__":
    main()
