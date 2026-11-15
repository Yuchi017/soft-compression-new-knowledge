"""Cost of refinement against the compressor's own forward pass (sec:cost): on 256 Wiki test passages, batch 16,
time (a) the compressor forward (compress), (b) one refinement step (decoder forward + backward on the reconstruction
loss, as in scripts/refine_dump.py), after 2 warm-up batches, with cuda synchronisation.

usage (ragtrain env): CUDA_VISIBLE_DEVICES=1 python scripts/cost_timing.py [--ckpt .../recon/step-1400]
out: results/cost_timing.json
"""
import argparse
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=os.path.join(ROOT, "ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400"))
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/pisco_qca_test1000.jsonl"))
    ap.add_argument("--n", type=int, default=256)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/cost_timing.json"))
    args = ap.parse_args()

    rows = load_rows(args.data, args.n, 0)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    collate = Collator(model, "recon")
    batches = [{k: v.cuda() for k, v in collate(rows[i:i + args.batch_size]).items()}
               for i in range(0, len(rows), args.batch_size)]
    t = {"compress": 0.0, "refine_step": 0.0}
    for b, batch in enumerate(batches):
        torch.cuda.synchronize(); t0 = time.time()
        with torch.no_grad():
            mem = model.compress(batch["comp_ids"], batch["comp_mask"]).float()
        torch.cuda.synchronize(); t1 = time.time()
        mem.requires_grad_(True)
        model._use("decoder")
        loss = model.model(inputs_embeds=model.decoder_embeds(batch["dec_ids"], mem.to(torch.bfloat16)),
                           attention_mask=batch["dec_mask"], labels=batch["labels"]).loss
        loss.backward()
        torch.cuda.synchronize(); t2 = time.time()
        if b >= 2:
            t["compress"] += t1 - t0
            t["refine_step"] += t2 - t1
    n = args.batch_size * (len(batches) - 2)
    res = {"ckpt": args.ckpt, "gpu": torch.cuda.get_device_name(), "batch_size": args.batch_size, "n_timed": n,
           "compress_s_per_passage": t["compress"] / n, "refine_step_s_per_passage": t["refine_step"] / n}
    res["k10_over_compress"] = 10 * res["refine_step_s_per_passage"] / res["compress_s_per_passage"]
    res["k50_over_compress"] = 50 * res["refine_step_s_per_passage"] / res["compress_s_per_passage"]
    json.dump(res, open(args.out, "w"), indent=2)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
