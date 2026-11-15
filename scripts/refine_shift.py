"""How does refinement move the vectors? Is the shift shared across passages (a policy a generator could learn)
or specific to each passage?

For each passage: original compressor output v and refined vectors v' (refine_dump output), delta = v' - v.
  rel_norm   : |delta| / |v|                          cos        : cos(v, v')
  shared     : |mean delta|^2 / mean |delta|^2  (share of the shift that is one common offset, per slot)
  linear R^2 : ridge regression delta ~ v (per slot, fit on 400 passages, R^2 on the other 100):
               how much of the shift is predictable from v alone
  spread     : mean distance between different passages' v (same slot), for scale

usage: python scripts/refine_shift.py --ckpt .../recon/step-1400 --data data/processed/pisco_qca_val.jsonl --n 500 \
           --mem_dir .../recon/step-1400/refined_k10/val
"""
import argparse
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--mem_dir", required=True)
    ap.add_argument("--save", default=None, help="save per-vector distances / cosines for plotting (.pt)")
    args = ap.parse_args()
    rows = load_rows(args.data, args.n, 0)
    seen = set()  # the same passage can serve several questions: keep one copy, or its twin is its nearest neighbour
    rows = [r for r in rows if not (r["context"] in seen or seen.add(r["context"]))]
    model = CompressRAG.load(args.ckpt).cuda().eval()
    collate = Collator(model, "recon")
    store = load_mem(args.mem_dir)
    orig = []
    with torch.no_grad():
        for i in range(0, len(rows), 16):
            b = {k: v.cuda() for k, v in collate(rows[i:i + 16]).items()}
            orig.append(model.compress(b["comp_ids"], b["comp_mask"]).to(torch.bfloat16).float().cpu())
    v = torch.cat(orig)                                         # [n, slots, hidden]
    r = torch.stack([store[x["id"]] for x in rows]).float()
    d = r - v
    print(f"passages {len(rows)}, slots {v.shape[1]}, hidden {v.shape[2]}")
    print(f"rel_norm |delta|/|v|   mean {(d.norm(dim=-1) / v.norm(dim=-1)).mean():.3f}")
    print(f"cos(v, v')             mean {torch.nn.functional.cosine_similarity(v, r, dim=-1).mean():.3f}")
    shared = (d.mean(0).norm(dim=-1) ** 2 / (d.norm(dim=-1) ** 2).mean(0))
    print("shared offset share per slot: " + " ".join(f"{x:.3f}" for x in shared))
    spread = torch.stack([torch.cdist(v[:, s], v[:, s]).sum() / (len(v) * (len(v) - 1)) for s in range(v.shape[1])])
    print("|delta| / passage spread per slot: " + " ".join(
        f"{x:.2f}" for x in d.norm(dim=-1).mean(0) / spread))
    # ridge delta ~ v per slot
    tr, te = slice(0, 400), slice(400, len(rows))
    r2 = []
    for s in range(v.shape[1]):
        X, Y = v[:, s], d[:, s]
        mu_x, mu_y = X[tr].mean(0), Y[tr].mean(0)
        Xt, Yt = X[tr] - mu_x, Y[tr] - mu_y
        lam = 1e-1 * Xt.pow(2).sum() / Xt.shape[0]
        K = Xt @ Xt.T + lam * torch.eye(Xt.shape[0])            # kernel form: n << hidden
        pred = (X[te] - mu_x) @ Xt.T @ torch.linalg.solve(K, Yt) + mu_y
        r2.append(1 - (Y[te] - pred).pow(2).sum() / (Y[te] - mu_y).pow(2).sum())
    print("linear R^2 (delta ~ v, held-out) per slot: " + " ".join(f"{x:.3f}" for x in r2))
    if args.save:  # all relative to |v|; pairs = different passages, same slot
        n, S = v.shape[0], v.shape[1]
        off = ~torch.eye(n, dtype=torch.bool)
        nn = torch.stack([torch.cdist(v[:, s], v[:, s]).masked_fill(~off, float("inf")).min(1).values for s in range(S)], 1)
        unit = lambda x: torch.nn.functional.normalize(x, dim=-1)
        cos_d = torch.stack([(unit(d[:, s]) @ unit(d[:, s]).T)[off] for s in range(S)])
        cos_v = torch.stack([(unit(v[:, s]) @ unit(v[:, s]).T)[off] for s in range(S)])
        torch.save({"shift_rel": d.norm(dim=-1) / v.norm(dim=-1), "nn_rel": nn / v.norm(dim=-1),
                    "cos_delta": cos_d, "cos_v": cos_v}, args.save)
        print(f"nearest other passage / |v|: median {(nn / v.norm(dim=-1)).median():.3f}; "
              f"shift / nearest: max {(d.norm(dim=-1) / nn).max():.3f}; cos between shifts: mean {cos_d.mean():.3f}, "
              f"cos between vectors: mean {cos_v.mean():.3f}  -> {args.save}")


if __name__ == "__main__":
    main()
