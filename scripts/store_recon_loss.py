"""Per-passage reconstruction loss of stored vectors under the original generator (adapters off), with the same
"repeat the passage" prompt and loss as refinement (scripts/refine_dump.py). Used to pick, label-free, the best of
several random moves of the same size (scripts/pipeline_random_bestof.sh).

usage (ragtrain env): python scripts/store_recon_loss.py --ckpt <ckpt> --data <test jsonl> --mem_dir <store> --out <json>
out: {id: mean token loss}
"""
import argparse
import json
import os
import sys

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from refine_dump import load_mem
from src.compress.data import Collator
from src.compress.model import CompressRAG


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--mem_dir", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    if os.path.exists(args.out):
        print("exists", args.out)
        return
    model = CompressRAG.load(args.ckpt).cuda().eval()
    store = load_mem(args.mem_dir)
    rows = [json.loads(l) for l in open(args.data)]
    collate = Collator(model, "recon", mem_store=store)
    model._use("decoder")
    res = {}
    for i in range(0, len(rows), args.batch_size):
        part = rows[i:i + args.batch_size]
        b = {k: v.cuda() for k, v in collate(part).items()}
        with model.model.disable_adapter():
            logits = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], b["mem"].to(torch.bfloat16)),
                                 attention_mask=b["dec_mask"]).logits.float()
        tgt = b["labels"][:, 1:]
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tgt.reshape(-1), ignore_index=-100,
                             reduction="none").view(tgt.shape)
        mask = (tgt != -100).float()
        for r, l in zip(part, ((ce * mask).sum(1) / mask.sum(1)).tolist()):
            res[r["id"]] = l
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(res, open(args.out, "w"))
    print("wrote", args.out, len(res))


if __name__ == "__main__":
    main()
