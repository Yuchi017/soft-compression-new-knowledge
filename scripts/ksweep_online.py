"""K curve with K as the inner loop: for each batch of questions, refine their passages up to max(K) and let the reader
answer from the vectors at every K, so running accuracy for all K is printed as the questions go (stop any time).

One checkpoint serves both roles: the reader (its decoder adapter on) and the refining generator (adapters off =
the original backbone; for Frozen-Comp and Joint this is the original generator of the main recipe). The start is
the checkpoint's own compressor output. Adam, lr --lr, deterministic trajectory.

usage (ragtrain env):
  python scripts/ksweep_online.py --ckpt <qa ckpt>/final --data <test> --name <name> [--n 200]
out: <ckpt>/ksweep/<name>.jsonl (per question: match per K), <name>.summary.json (per K: match, QA token F1, leak,
     recon loss, shift, seconds per passage; with --check N also, at the K in --rewrite_ks, the original generator's
     rewrite of the first N passages: token F1 and answer kept)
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
from recon_eval import gold
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import token_f1
from src.metrics import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="context")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ks", default="1,3,5,10,20,30,40,50,60,70,80,90,100")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--check", type=int, default=0, help="rewrite check on the first N passages")
    ap.add_argument("--rewrite_ks", default="0,1,3,5,10,20,30,50,100")
    args = ap.parse_args()
    ks = [0] + sorted(int(k) for k in args.ks.split(","))

    rows = [{**r, "context": r[args.field]} for r in load_rows(args.data, args.n)]
    for r in rows:  # counterfactual rows: gold = this passage's answers, leak = the original answers
        keep, avoid = gold(r, args.field)
        r["_keep"], r["_avoid"] = (keep if "sub_answers" in r else r["answers"]), avoid
        if "sub_answers" in r:
            r["answers"] = keep
    model = CompressRAG.load(args.ckpt).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    recon = Collator(model, "recon")
    recon_gen = Collator(model, "recon", for_generation=True)
    rewrite_ks = {int(k) for k in args.rewrite_ks.split(",")} & set(ks)
    rw_f1, rw_kept = {k: [] for k in rewrite_ks}, {k: [] for k in rewrite_ks}
    store = {}
    qa = Collator(model, "qa", for_generation=True, mem_store=store)
    ok = {k: [] for k in ks}
    f1 = {k: [] for k in ks}
    leak = {k: [] for k in ks}
    loss_at, shift_at = {k: [] for k in ks[1:]}, {k: [] for k in ks[1:]}
    recs, t_refine = [], 0.0
    out_dir = os.path.join(args.ckpt, "ksweep")
    os.makedirs(out_dir, exist_ok=True)
    for i in range(0, len(rows), args.batch_size):
        part = rows[i:i + args.batch_size]
        b = {k: v.cuda() for k, v in recon(part).items()}
        with torch.no_grad():
            mem0 = model.compress(b["comp_ids"], b["comp_mask"]).float()
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        answers = {}
        n_rw = max(0, min(len(part), args.check - i))

        def answer(k, m):
            store.clear()
            store.update({r["id"]: v for r, v in zip(part, m.to(torch.bfloat16))})
            g = {kk: v.cuda() for kk, v in qa(part).items()}
            with torch.no_grad():
                answers[k] = model.generate(**g, max_new_tokens=32)
            if k in rewrite_ks and n_rw:  # original generator rewrites the passage from the same vectors
                g = {kk: v.cuda() for kk, v in recon_gen(part[:n_rw]).items()}
                with torch.no_grad(), model.model.disable_adapter():
                    outs = model.generate(g["dec_ids"], g["dec_mask"], mem=m[:n_rw].to(torch.bfloat16), max_new_tokens=220)
                rw_f1[k] += [token_f1(o, r["context"]) for o, r in zip(outs, part)]
                rw_kept[k] += [float(match(o, r["_keep"])) for o, r in zip(outs, part)]

        answer(0, mem0)
        torch.cuda.synchronize(); t0 = time.time()
        for step in range(1, ks[-1] + 1):
            model._use("decoder")
            with model.model.disable_adapter():
                loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem.to(torch.bfloat16)),
                                   attention_mask=b["dec_mask"], labels=b["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in loss_at:
                torch.cuda.synchronize(); t_refine += time.time() - t0
                loss_at[step].append(loss.item())
                shift_at[step].append(((mem.detach() - mem0).norm(dim=-1) / mem0.norm(dim=-1)).mean().item())
                answer(step, mem.detach())
                torch.cuda.synchronize(); t0 = time.time()
        for j, r in enumerate(part):
            rec = {"id": r["id"], "question": r["question"]}
            for k in ks:
                ok[k].append(float(match(answers[k][j], r["_keep"])))
                f1[k].append(max(token_f1(answers[k][j], a) for a in r["_keep"]))
                rec[f"k{k}"] = ok[k][-1]
                if r["_avoid"]:
                    leak[k].append(float(match(answers[k][j], r["_avoid"])))
            recs.append(rec)
        n = len(ok[0])
        print(f"{n}/{len(rows)}  " + "  ".join(f"k{k} {sum(ok[k]) / n:.3f}" for k in ks), flush=True)

    mean = lambda xs: sum(xs) / len(xs) if xs else None
    summary = {f"k{k}": {"match": mean(ok[k]), "f1": mean(f1[k]), "leak": mean(leak[k]),
                         "loss": mean(loss_at.get(k, [])), "shift": mean(shift_at.get(k, [])) or 0.0,
                         "rewrite_f1": mean(rw_f1.get(k, [])), "answer_kept": mean(rw_kept.get(k, []))} for k in ks}
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    json.dump({**vars(args), "n_rows": len(rows), "sec_per_passage_per_step": t_refine / len(rows) / ks[-1],
               "per_k": summary}, open(os.path.join(out_dir, f"{args.name}.summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
