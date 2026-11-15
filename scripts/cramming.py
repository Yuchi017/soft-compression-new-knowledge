"""Optimization-only baseline (Kuratov et al. 2025, "Cramming 1568 tokens into a single vector"): no compressor; each
passage's n vectors start from random noise and are optimized on the original generator's reconstruction loss.

Protocol as in their Appendix A: AdamW, lr 1e-2, betas (0.9, 0.9), weight decay 0.01, at most --max_steps (5,000)
steps, early stop per passage once the teacher-forced token accuracy reaches 1.0. A stopped passage keeps the vectors
of the step at which it reached 1.0 (later updates of its batch are undone). Generator frozen, decoder LoRA off.
Init (--init): "embed" = N(0, s^2) with s the std of the generator's input token embeddings (plain random start);
"stats" = per-slot mean + noise with the std of compressor outputs (scripts/refine_eval.py --init random);
"compressor" = the compressor's output (same protocol from the amortized start).

usage (ragtrain env):
  python scripts/cramming.py --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400 --data data/processed/pisco_qca_test200.jsonl \
      --out ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400/cramming/qca_test200
out: <out>/shard_00000.pt (refine_dump format: {"ids", "mem" bf16, "loss"}, readable by qa_eval.py --mem_dir),
     <out>/per_passage.jsonl {id, steps, acc, loss, sec}, <out>/meta.json (means, --check exact copy / token F1)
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
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1


def per_sample(logits, labels):
    """(mean token CE, token accuracy) per sample, teacher forced, over label positions."""
    tgt = labels[:, 1:]
    mask = tgt != -100
    lg, t = logits[:, :-1][mask], tgt[mask]  # label positions only, bf16 [tokens, vocab]
    ce_tok = torch.nn.functional.cross_entropy(lg.float(), t, reduction="none")
    hit = (lg.argmax(-1) == t).float()
    row = mask.nonzero()[:, 0]
    n = mask.sum(1).clamp(min=1)
    ce = torch.zeros(len(labels), device=labels.device).index_add(0, row, ce_tok) / n
    acc = torch.zeros(len(labels), device=labels.device).index_add(0, row, hit) / n
    return ce, acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="recon checkpoint (the generator is used with its LoRA off)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--init", choices=["embed", "stats", "compressor"], default="embed")
    ap.add_argument("--max_steps", type=int, default=5000)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--check", type=int, default=200)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data, args.n, args.seed)]
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model._use("decoder")
    collate = Collator(model, "recon")
    os.makedirs(args.out, exist_ok=True)
    gen = torch.Generator(device="cuda").manual_seed(args.seed)

    with torch.no_grad():
        b = {k: v.cuda() for k, v in collate(rows[:args.batch_size]).items()}
        ref = model.compress(b["comp_ids"], b["comp_mask"]).float()
        emb_std = model.model.get_input_embeddings().weight.float().std().item()
    slot_mean, slot_std = ref.mean(0), ref.std(0).mean(-1, keepdim=True)

    mems, records, t_all = [], [], time.time()
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        batch = {k: v.cuda() for k, v in collate(chunk).items()}
        shape = (len(chunk),) + tuple(ref.shape[1:])
        noise = torch.randn(shape, device="cuda", generator=gen)
        mem0 = slot_mean + slot_std * noise if args.init == "stats" else emb_std * noise
        if args.init == "compressor":  # same protocol from the amortized start, for the steps-to-lossless comparison
            with torch.no_grad():
                mem0 = model.compress(batch["comp_ids"], batch["comp_mask"]).float()
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.AdamW([mem], lr=args.lr, betas=(0.9, 0.9), weight_decay=0.01)
        done = torch.zeros(len(chunk), dtype=torch.bool, device="cuda")
        kept, steps = mem0.clone(), torch.full((len(chunk),), args.max_steps)
        kept_ce, kept_acc = torch.zeros(len(chunk), device="cuda"), torch.zeros(len(chunk), device="cuda")
        t0 = time.time()
        for step in range(args.max_steps + 1):
            with model.model.disable_adapter():
                out = model.model(inputs_embeds=model.decoder_embeds(batch["dec_ids"], mem.to(torch.bfloat16)),
                                  attention_mask=batch["dec_mask"])
            ce, acc = per_sample(out.logits, batch["labels"])
            with torch.no_grad():
                new = (acc >= 1.0) & ~done
                kept[new] = mem.detach()[new]
                kept_ce[new], kept_acc[new] = ce.detach()[new], acc.detach()[new]
                steps[new.cpu()] = step
                done |= new
            if done.all() or step == args.max_steps:
                break
            loss = ce[~done].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            kept[~done] = mem.detach()[~done]
            kept_ce[~done], kept_acc[~done] = ce.detach()[~done], acc.detach()[~done]
        sec = (time.time() - t0) / len(chunk)
        mems.append(kept.to(torch.bfloat16).cpu())
        records += [{"id": r["id"], "steps": int(s), "acc": float(a), "loss": float(c), "sec": sec}
                    for r, s, a, c in zip(chunk, steps.tolist(), kept_acc.tolist(), kept_ce.tolist())]
        print(f"{i + len(chunk)}/{len(rows)}  steps mean {steps.float().mean():.0f} max {steps.max()}  "
              f"solved {done.float().mean():.2f}  {sec:.1f} s/passage", flush=True)

    torch.save({"ids": [r["id"] for r in rows], "mem": torch.cat(mems), "loss": [x["loss"] for x in records]},
               os.path.join(args.out, "shard_00000.pt"))
    with open(os.path.join(args.out, "per_passage.jsonl"), "w") as f:
        f.writelines(json.dumps(x) + "\n" for x in records)
    meta = {**vars(args), "n_rows": len(rows), "emb_std": emb_std,
            "solved": sum(x["acc"] >= 1.0 for x in records) / len(records),
            "steps_mean": sum(x["steps"] for x in records) / len(records),
            "steps_median": sorted(x["steps"] for x in records)[len(records) // 2],
            "sec_per_passage": (time.time() - t_all) / len(rows)}
    if args.check:  # free-running rewrite from the stored (bf16) vectors
        store, rgen = load_mem(args.out), Collator(model, "recon", for_generation=True)
        sample, preds = rows[:args.check], []
        for i in range(0, len(sample), args.batch_size):
            part = sample[i:i + args.batch_size]
            g = {k: v.cuda() for k, v in rgen(part).items()}
            with model.model.disable_adapter():
                preds += model.generate(g["dec_ids"], g["dec_mask"], mem=torch.stack([store[r["id"]] for r in part]).cuda(),
                                        max_new_tokens=220)
        meta["check_exact"] = sum(p == r["context"].strip() for p, r in zip(preds, sample)) / len(sample)
        meta["check_f1"] = sum(token_f1(p, r["context"]) for p, r in zip(preds, sample)) / len(sample)
    print(json.dumps({k: meta[k] for k in ("solved", "steps_mean", "steps_median", "sec_per_passage", "check_exact",
                                           "check_f1") if k in meta}))
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
