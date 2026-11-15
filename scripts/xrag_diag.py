"""Why does refinement not move xRAG? Diagnosis on 50 Web QA passages (gold passage, top-1).

Adam's step is ~lr per coordinate whatever the gradient scale, so lr only means something relative to the scale of
the token being optimized. We log the scale of xRAG's projected token against Mistral's token embeddings, then run
the refinement of scripts/xrag_eval.py (same paraphrase-pretraining reconstruction format) at several lr, 50 steps,
logging the reconstruction loss curve, the relative distance moved, rewrite F1 and QA (BERGEN template / metric)
at steps 0, 10, 50.
Low loss + higher F1 at a larger lr -> the null result on the BERGEN sets is an lr-scale problem;
no lr moves the loss -> a capacity limit of the single token.

usage (ragtrain env): CUDA_VISIBLE_DEVICES=1 python scripts/xrag_diag.py [--n 50 --lrs 1e-2,1e-1,1]
out: results/xrag_bergen/diag_webqa50.json
"""
import argparse
import json
import os
import random
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from transformers import AutoModel, AutoTokenizer, MistralForCausalLM

from src.compress.recon_metrics import token_f1
from src.metrics import norm
from xrag_eval import QA_TEMPLATE, RECON_PROMPT, SFR, TOKEN, XRAG, cut, load_projector


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/webqa5v2_test200.jsonl"))
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--lrs", default="1e-2,1e-1,1")
    ap.add_argument("--batch_size", type=int, default=10)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/xrag_bergen/diag_webqa50.json"))
    args = ap.parse_args()

    rows = random.Random(0).sample([json.loads(l) for l in open(args.data)], args.n)
    from huggingface_hub import snapshot_download
    path = snapshot_download(XRAG, allow_patterns=["*.bin", "*.json", "*.model"])
    tok = AutoTokenizer.from_pretrained(path, use_fast=False, padding_side="left")
    tok.pad_token = tok.pad_token or tok.unk_token
    llm = MistralForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
    proj = load_projector(path, llm.config.hidden_size).to(torch.bfloat16).cuda().eval()
    rtok = AutoTokenizer.from_pretrained(SFR)
    retriever = AutoModel.from_pretrained(SFR, dtype=torch.bfloat16).cuda().eval()
    for p in list(llm.parameters()) + list(proj.parameters()) + list(retriever.parameters()):
        p.requires_grad_(False)
    token_id = tok.convert_tokens_to_ids(TOKEN)
    emb = llm.get_input_embeddings()

    @torch.no_grad()
    def encode(docs):
        r = rtok(docs, max_length=180, padding=True, truncation=True, return_tensors="pt").to("cuda")
        h = retriever(**r).last_hidden_state
        last = r["attention_mask"].sum(1) - 1
        e = h[torch.arange(len(docs), device="cuda"), last] if rtok.padding_side == "right" else h[:, -1]
        return proj(e).float()

    def embeds(ids, z):
        x = emb(ids)
        return x.masked_scatter((ids == token_id).unsqueeze(-1), z.to(x.dtype))

    @torch.no_grad()
    def generate(prompts, z, max_new_tokens):
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        out = llm.generate(inputs_embeds=embeds(enc["input_ids"], z), attention_mask=enc["attention_mask"],
                           max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id)
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    prompt_ids = tok(RECON_PROMPT)["input_ids"]

    def recon_batch(docs):
        seqs, labs = [], []
        for d in docs:
            tgt = tok(d.strip(), add_special_tokens=False)["input_ids"][:180] + [tok.eos_token_id]
            seqs.append(prompt_ids + tgt)
            labs.append([-100] * len(prompt_ids) + tgt)
        L = max(map(len, seqs))
        ids = torch.tensor([s + [tok.pad_token_id] * (L - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs]).cuda()
        return ids, mask, torch.tensor([l + [-100] * (L - len(l)) for l in labs]).cuda()

    def per_sample_loss(ids, mask, labels, z):
        logits = llm(inputs_embeds=embeds(ids, z), attention_mask=mask).logits[:, :-1].float()
        lab = labels[:, 1:]
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab, ignore_index=-100, reduction="none")
        return ce.sum(1) / (lab != -100).sum(1)

    W = emb.weight.float()
    real = W[W.norm(dim=1) > 0]
    scale = {"token_emb_norm_mean": real.norm(dim=1).mean().item(), "token_emb_coord_std": real.std().item()}
    report = {"args": vars(args), "scale": scale, "runs": {}}
    zs = []
    for i in range(0, len(rows), args.batch_size):
        zs.append(encode([r["context"] for r in rows[i:i + args.batch_size]]))
    z_all = torch.cat(zs)
    scale.update({"xrag_norm_mean": z_all.norm(dim=1).mean().item(), "xrag_coord_std": z_all.std().item(),
                  "xrag_coord_absmax_mean": z_all.abs().max(1).values.mean().item()})
    print(json.dumps(scale, indent=1), flush=True)

    checkpoints = (0, 10, args.steps)
    for lr in [float(x) for x in args.lrs.split(",")]:
        curve = [0.0] * (args.steps + 1)
        f1 = {k: [] for k in checkpoints}
        qa = {k: [] for k in checkpoints}
        moved = {k: [] for k in checkpoints}
        for b, i in enumerate(range(0, len(rows), args.batch_size)):
            chunk = rows[i:i + args.batch_size]
            docs = [r["context"] for r in chunk]
            qa_prompts = [QA_TEMPLATE.format(document=TOKEN, question=r["question"]) for r in chunk]
            ids, mask, labels = recon_batch(docs)
            z0 = zs[b]
            z = z0.clone().requires_grad_(True)
            opt = torch.optim.Adam([z], lr=lr)

            def record(step):
                zd = z.detach()
                moved[step] += ((zd - z0).norm(dim=1) / z0.norm(dim=1)).tolist()
                f1[step] += [token_f1(p, d) for p, d in zip(generate([RECON_PROMPT] * len(chunk), zd, 220), docs)]
                ans = generate(qa_prompts, zd, 100)
                qa[step] += [float(any(norm(a) in norm(cut(p)) for a in r["answers"])) for p, r in zip(ans, chunk)]

            record(0)
            for step in range(1, args.steps + 1):
                loss = per_sample_loss(ids, mask, labels, z)
                curve[step - 1] += loss.sum().item()
                opt.zero_grad()
                loss.mean().backward()
                opt.step()
                if step in checkpoints:
                    record(step)
            with torch.no_grad():
                curve[args.steps] += per_sample_loss(ids, mask, labels, z).sum().item()
        mean = lambda xs: sum(xs) / len(xs)
        run = {"loss": {s: curve[s] / len(rows) for s in (0, 1, 5, 10, 20, 30, 40, 50) if s <= args.steps},
               "rewrite_f1": {k: mean(v) for k, v in f1.items()}, "qa_bergen": {k: mean(v) for k, v in qa.items()},
               "rel_move": {k: mean(v) for k, v in moved.items()}}
        report["runs"][str(lr)] = run
        print(f"lr {lr}: {json.dumps(run)}", flush=True)
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    json.dump(report, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
