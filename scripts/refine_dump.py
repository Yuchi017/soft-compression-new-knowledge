"""Refine the compressed vectors of a whole data file and save them (inputs for training / evaluating on refined vectors).

Same refinement as scripts/refine_eval.py (compressor start, Adam on the original generator's reconstruction loss,
all weights frozen), without the probes in between. Rows are selected exactly as scripts/train.py does
(load_rows: shuffle with --seed, keep the first --n), so --n 44800 gives the rows qa_C was trained on.

usage (ragtrain env):
  python scripts/refine_dump.py --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400 --data data/processed/pisco_qca_train.jsonl \
      --n 44800 --steps 10 --out ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400/refined_k10/pisco_qca_train
  test sets: --data data/processed/qca_swap_test1000.jsonl --field org_context --out .../refined_k10/swap_org
out: <out>/shard_00000.pt ... ({"ids", "mem" bf16 [rows, n_mem, hidden], "loss"}), <out>/meta.json;
     finished shards are skipped, so an interrupted run can be restarted with the same command.
     --check N: rewrite the first N refined passages and report the exact-copy rate (meta.json).
"""
import argparse
import contextlib
import glob
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1


def load_mem(mem_dir):
    """{id: bf16 tensor [n_mem, hidden]} from a refine_dump output directory."""
    store = {}
    for path in sorted(glob.glob(os.path.join(mem_dir, "shard_*.pt"))):
        shard = torch.load(path)
        store.update(zip(shard["ids"], shard["mem"]))
    return store


def refine(model, batch, steps, lr, original_generator=False):
    """Compressor output -> `steps` Adam updates on the reconstruction loss. Returns (mem fp32, last loss per batch).
    original_generator: switch the decoder LoRA off for the loss (when it was trained, e.g. setup D); otherwise the
    decoder adapter is used, which in a recon checkpoint is untrained, i.e. the original generator anyway."""
    with torch.no_grad():
        mem = model.compress(batch["comp_ids"], batch["comp_mask"]).float()
    mem.requires_grad_(True)
    opt = torch.optim.Adam([mem], lr=lr)
    model._use("decoder")
    ctx = model.model.disable_adapter if original_generator else contextlib.nullcontext
    loss = None
    for _ in range(steps):
        with ctx():
            loss = model.model(inputs_embeds=model.decoder_embeds(batch["dec_ids"], mem.to(torch.bfloat16)),
                               attention_mask=batch["dec_mask"], labels=batch["labels"]).loss
        opt.zero_grad()
        loss.backward()
        opt.step()
    return mem.detach(), (loss.item() if loss is not None else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="recon checkpoint (its decoder adapter must be untrained)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--shard_size", type=int, default=2048)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--original_generator", action="store_true",
                    help="refine (and --check) with the decoder LoRA off: for checkpoints whose decoder was trained (setup D)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--n_mem", type=int, default=None, help="pool models: number of vectors per passage; nested <MEM> models: read the first n_mem vectors")
    args = ap.parse_args()
    assert args.shard_size % args.batch_size == 0

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data, args.n, args.seed)]
    model = CompressRAG.load(args.ckpt, **({'n_mem': args.n_mem} if args.n_mem else {})).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    collate = Collator(model, "recon")
    os.makedirs(args.out, exist_ok=True)

    t0, done = time.time(), 0
    for s in range(0, len(rows), args.shard_size):
        path = os.path.join(args.out, f"shard_{s // args.shard_size:05d}.pt")
        if os.path.exists(path):
            continue
        chunk, mems, losses = rows[s:s + args.shard_size], [], []
        for i in range(0, len(chunk), args.batch_size):
            batch = {k: v.cuda() for k, v in collate(chunk[i:i + args.batch_size]).items()}
            mem, loss = refine(model, batch, args.steps, args.lr, args.original_generator)
            mems.append(mem.to(torch.bfloat16).cpu())
            losses.append(loss)
        torch.save({"ids": [r["id"] for r in chunk], "mem": torch.cat(mems), "loss": losses}, path + ".tmp")
        os.replace(path + ".tmp", path)
        done += len(chunk)
        rate = (time.time() - t0) / done
        print(f"{s + len(chunk)}/{len(rows)}  {rate:.3f} s/passage  last loss {losses[-1] if losses[-1] is None else round(losses[-1], 4)}  "
              f"eta {rate * (len(rows) - s - len(chunk)) / 60:.0f} min", flush=True)

    meta = {**vars(args), "n_rows": len(rows), "sec_per_passage": (time.time() - t0) / done if done else None}
    if args.check:  # exact-copy rate of the stored (bf16) vectors
        store, gen = load_mem(args.out), Collator(model, "recon", for_generation=True)
        sample = rows[:args.check]
        preds = []
        for i in range(0, len(sample), args.batch_size):
            part = sample[i:i + args.batch_size]
            b = {k: v.cuda() for k, v in gen(part).items()}
            with (model.model.disable_adapter() if args.original_generator else contextlib.nullcontext()):
                preds += model.generate(b["dec_ids"], b["dec_mask"], mem=torch.stack([store[r["id"]] for r in part]).cuda(),
                                        max_new_tokens=220)
        meta["check_exact"] = sum(p == r["context"].strip() for p, r in zip(preds, sample)) / len(sample)
        meta["check_f1"] = sum(token_f1(p, r["context"]) for p, r in zip(preds, sample)) / len(sample)
        print(f"check on {len(sample)}: exact copy {meta['check_exact']:.3f}  token F1 {meta['check_f1']:.4f}")
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
