"""PISCO: how well does base Mistral reconstruct a passage from PISCO's vectors along the refinement trajectory?

Gold passages of the first --n Web QA questions (same seeded sample as scripts/pisco_webqa5.py), each compressed by
PISCO into 8 vectors, refined with base Mistral's reconstruction loss (Adam, --lr) up to max(K); at every K in --ks
base Mistral rewrites the passage from the vectors: token F1, answer kept (the gold answer is in the rewrite),
reconstruction loss. Same prompt and loss as pisco_webqa5.py.
On counterfactual sets (rows with org_answers) also leak: the original, pre-substitution answer is in the rewrite.
--dump writes per-passage rewrites at every K (to join with the QA outcome of pisco_webqa5.py on the same ids).

usage (ragc env): CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/ragc/bin/python scripts/pisco_recon_k.py --n 100 --name webqa5v2_n100
  ... --data data/processed/pisco_gold_swap.jsonl --n 0 --ks 10,50 --dump --name gold_swap
out: results/pisco_webqa5/recon_<name>_lr<lr>.json (+ .jsonl with --dump)
"""
import argparse
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import token_f1
from src.metrics import match
from src.models import load_model

INSTRUCTION = "Repeat the background document word for word."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/webqa5v2_test.jsonl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ks", default="10,30,50,100")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--max_target", type=int, default=192)
    ap.add_argument("--dump", action="store_true")
    args = ap.parse_args()
    ks = sorted(int(k) for k in args.ks.split(","))

    rows = [json.loads(l) for l in open(args.data)]
    rows = random.Random(args.seed).sample(rows, args.n) if 0 < args.n < len(rows) else rows  # --n 0: all
    model = load_model("pisco")
    for p in model.parameters():
        p.requires_grad_(False)
    tok, dec = model.decoder_tokenizer, model.decoder
    mem_ids = tok.mem_token_ids_pt.cuda()
    emb = dec.get_input_embeddings()
    model.generation_top_k = 1
    prompt = model.blend_prompt_and_memory_tokens(INSTRUCTION)
    prompt_ids = tok(prompt, add_special_tokens=False)["input_ids"]

    def base(fn):
        dec.disable_adapters()
        try:
            return fn()
        finally:
            dec.enable_adapters()

    def embed(ids, mem):
        x = emb(ids)
        return x.masked_scatter(torch.isin(ids, mem_ids).unsqueeze(-1), mem.to(x.dtype).reshape(-1, x.size(-1)))

    @torch.no_grad()
    def rewrite(mem):
        ids = tok([prompt] * mem.size(0), return_tensors="pt", padding="longest", add_special_tokens=False)["input_ids"].cuda()
        out = base(lambda: dec.generate(inputs_embeds=embed(ids, mem), attention_mask=torch.ones_like(ids),
                                        generation_config=model.generation_config, max_new_tokens=220))
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    mean = lambda xs: sum(xs) / len(xs) if xs else None
    res = {k: {"f1": [], "kept": [], "leak": [], "loss": []} for k in [0] + ks}
    recs = []
    for i in range(0, len(rows), args.batch_size):
        part = rows[i:i + args.batch_size]
        docs = [r["context"] for r in part]
        seqs, labs = [], []
        for d in docs:
            tgt = tok(d, add_special_tokens=False)["input_ids"][:args.max_target] + [tok.eos_token_id]
            seqs.append(prompt_ids + tgt)
            labs.append([-100] * len(prompt_ids) + tgt)
        L = max(map(len, seqs))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs]).cuda()
        labels = torch.tensor([l + [-100] * (L - len(l)) for l in labs]).cuda()
        with torch.no_grad():
            mem0 = model.compress_documents(docs).float()
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)

        def record(k, m, loss):
            outs = rewrite(m)
            res[k]["f1"] += [token_f1(o, d) for o, d in zip(outs, docs)]
            res[k]["kept"] += [float(match(o, r["answers"])) for o, r in zip(outs, part)]
            res[k]["leak"] += [float(match(o, r["org_answers"])) for o, r in zip(outs, part) if r.get("org_answers")]
            for j, (o, r) in enumerate(zip(outs, part)):
                if k == 0:
                    recs.append({"id": r["id"]})
                recs[i + j][f"k{k}"] = o
            if loss is not None:
                res[k]["loss"].append(loss)

        with torch.no_grad():
            l0 = base(lambda: dec(inputs_embeds=embed(ids, mem0), attention_mask=mask, labels=labels).loss).item()
        record(0, mem0, l0)
        for step in range(1, ks[-1] + 1):
            loss = base(lambda: dec(inputs_embeds=embed(ids, mem), attention_mask=mask, labels=labels).loss)
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in res:
                record(step, mem.detach(), loss.item())
        n = len(res[0]["f1"])
        print(f"{n}/{len(rows)}  " + "  ".join(
            f"k{k} F1 {sum(v['f1']) / n:.3f} kept {sum(v['kept']) / n:.2f}" + (f" leak {mean(v['leak']):.2f}" if v["leak"] else "") for k, v in res.items()), flush=True)

    out = {f"k{k}": {"rewrite_f1": mean(v["f1"]), "answer_kept": mean(v["kept"]), "leak": mean(v["leak"]), "loss": mean(v["loss"])}
           for k, v in res.items()}
    path = os.path.join(ROOT, "results", "pisco_webqa5", f"recon_{args.name}_lr{args.lr:g}.json")
    json.dump({**vars(args), "per_k": out}, open(path, "w"), indent=2)
    if args.dump:
        with open(path[:-5] + ".jsonl", "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
