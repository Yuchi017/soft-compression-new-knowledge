"""PISCO (naver/pisco-mistral) on Web QA with 5 passages per question, as in PISCO's own top-5 setting.

Per question, the 5 passages are compressed independently (8 vectors each) and read together by PISCO's decoder.
Refinement (our recipe): start from PISCO's compressor output, K Adam steps (lr 1e-2) per passage on the
reconstruction loss of the BASE Mistral-7B-Instruct (all adapters off, i.e. the task-untouched backbone), then
PISCO's QA decoder reads the refined vectors. Everything stays frozen.
Also: base Mistral on the 5 raw passages (upper bound) and with no passage (closed-book), same PISCO prompt;
and, on the gold passages of the first --check questions, base-Mistral rewrite F1 before / after refinement.

Also used for the BERGEN test sets (scripts/build_bergen.py): rows without gold_pos use contexts[0] for the rewrite
check; --max_new_tokens 128 as in PISCO's evaluation; *_bergen_ok = BERGEN's metric M (normalized label is a
substring of the normalized prediction, not only whole words).

usage (ragc env, transformers 4.48 for PISCO's remote code):
  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/ragc/bin/python scripts/pisco_webqa5.py --n 300 --name webqa5_n300
  ... --data data/processed/bergen_kilt_nq.jsonl --max_new_tokens 128 --out_dir results/pisco_bergen --name kilt_nq_k10
out: results/pisco_webqa5/<name>.jsonl (per question), <name>.summary.json
"""
import argparse
import json
import os
import random
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import token_f1
from src.metrics import match, norm
from src.models import load_model

INSTRUCTION = "Repeat the background document word for word."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/webqa5v2_test.jsonl"))
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--start", type=int, default=0, help="skip the first N sampled questions (the seeded sample is prefix-stable)")
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=4, help="questions per batch (x5 passages)")
    ap.add_argument("--max_target", type=int, default=192)
    ap.add_argument("--check", type=int, default=100, help="rewrite check on the gold passages of the first N questions")
    ap.add_argument("--lora", default=None, help="adapter state from scripts/pisco_qa.py train_full (<run>/step-N/lora.pt)")
    ap.add_argument("--snap", default="", help="also answer from the vectors after these step counts, e.g. 10,20")
    ap.add_argument("--no_text", action="store_true", help="skip the upper bound / closed-book (already measured)")
    ap.add_argument("--max_new_tokens", type=int, default=32)
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "pisco_webqa5"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    rows = rows[args.start:]
    n_ctx = len(rows[0]["contexts"])  # passages per question (5 for Web QA / BERGEN, 1 for the gold-passage sets)
    model = load_model("pisco")
    for p in model.parameters():
        p.requires_grad_(False)
    if args.lora:  # continued-training checkpoint (scripts/pisco_qa.py train_full): both adapters
        state = torch.load(args.lora)
        named = dict(model.decoder.named_parameters())
        assert set(state) <= set(named) and len(state) > 0
        with torch.no_grad():
            for n, v in state.items():
                named[n].copy_(v.to(named[n].dtype))
        print(f"loaded {len(state)} adapter tensors from {args.lora}", flush=True)
    tok, dec = model.decoder_tokenizer, model.decoder
    mem_ids = tok.mem_token_ids_pt.cuda()
    emb_layer = dec.get_input_embeddings()
    block = "".join(tok.mem_tokens) + tok.sep_token

    def base(fn):
        dec.disable_adapters()  # transformers-native PEFT integration
        try:
            return fn()
        finally:
            dec.enable_adapters()

    def prompt(question, k):
        model.generation_top_k = k
        return model.blend_prompt_and_memory_tokens(question)

    @torch.no_grad()
    def text_qa(chunk, with_docs):
        """Base Mistral, PISCO prompt, raw passages in place of the memory blocks (or none: closed-book)."""
        ps = []
        for r in chunk:
            p = prompt(r["question"], n_ctx)
            for c in r["contexts"]:
                p = p.replace(block, (c + "\n") if with_docs else "", 1)
            ps.append(p)
        enc = tok(ps, return_tensors="pt", padding="longest", add_special_tokens=False).to("cuda")
        out = base(lambda: dec.generate(**enc, generation_config=model.generation_config, max_new_tokens=args.max_new_tokens))
        return [s.strip() for s in tok.batch_decode(out[:, enc["input_ids"].size(1):], skip_special_tokens=True)]

    @torch.no_grad()
    def pisco_qa(questions, mem):
        model.generation_top_k = n_ctx
        out = model.generate_from_compressed_documents_and_questions(
            questions=questions, compressed_documents=mem.to(torch.bfloat16), max_new_tokens=args.max_new_tokens)
        return [s.strip() for s in out]

    recon_prompt = tok(prompt(INSTRUCTION, 1), add_special_tokens=False)["input_ids"]

    def recon_batch(docs):
        seqs, labs = [], []
        for d in docs:
            tgt = tok(d, add_special_tokens=False)["input_ids"][:args.max_target] + [tok.eos_token_id]
            seqs.append(recon_prompt + tgt)
            labs.append([-100] * len(recon_prompt) + tgt)
        L = max(map(len, seqs))
        pad = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        ids = torch.tensor([s + [pad] * (L - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs]).cuda()
        return ids, mask, torch.tensor([l + [-100] * (L - len(l)) for l in labs]).cuda()

    def recon_loss(ids, mask, labels, mem):
        x = emb_layer(ids)
        x = x.masked_scatter(torch.isin(ids, mem_ids).unsqueeze(-1), mem.to(x.dtype).reshape(-1, x.size(-1)))
        return dec(inputs_embeds=x, attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def base_rewrite(mem):
        model.generation_top_k = 1
        ps = [prompt(INSTRUCTION, 1)] * mem.size(0)
        ids = tok(ps, return_tensors="pt", padding="longest", add_special_tokens=False)["input_ids"].cuda()
        x = emb_layer(ids)
        x = x.masked_scatter(torch.isin(ids, mem_ids).unsqueeze(-1), mem.to(x.dtype).reshape(-1, x.size(-1)))
        out = base(lambda: dec.generate(inputs_embeds=x, attention_mask=torch.ones_like(ids),
                                        generation_config=model.generation_config, max_new_tokens=220))
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    snaps = sorted(int(x) for x in args.snap.split(",") if x)
    t0, recs, f1 = time.time(), [], {"start": [], "refined": []}
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        qs = [r["question"] for r in chunk]
        docs = [c for r in chunk for c in r["contexts"]]
        upper, closed = ([""] * len(chunk),) * 2 if args.no_text else (text_qa(chunk, True), text_qa(chunk, False))
        with torch.no_grad():
            mem0 = model.compress_documents(docs).float()
        orig = pisco_qa(qs, mem0)
        ids, mask, labels = recon_batch(docs)
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        snap_ans = {}
        for step in range(1, args.steps + 1):
            loss = base(lambda: recon_loss(ids, mask, labels, mem))
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in snaps:
                snap_ans[step] = pisco_qa(qs, mem.detach())
        mem = mem.detach()
        refined = pisco_qa(qs, mem)
        if i < args.check:
            gold = torch.tensor([j * n_ctx + r.get("gold_pos", 0) for j, r in enumerate(chunk)]).cuda()
            for key, m in (("start", mem0), ("refined", mem)):
                f1[key] += [token_f1(p, r["context"]) for p, r in zip(base_rewrite(m[gold]), chunk)]
        for j, (r, u, c, o, f) in enumerate(zip(chunk, upper, closed, orig, refined)):
            recs.append({**{f"pisco_ref_k{k}_ok": float(match(a[j], r["answers"])) for k, a in snap_ans.items()},
                         **{f"pisco_ref_k{k}_bergen_ok": float(any(norm(x) in norm(a[j]) for x in r["answers"])) for k, a in snap_ans.items()},
                         **{f"pisco_ref_k{k}": a[j] for k, a in snap_ans.items()},"id": r["id"], "question": r["question"], "answers": r["answers"], "gold_pos": r.get("gold_pos"),
                         "general": r.get("general"), "upper": u, "closed": c, "pisco": o, "pisco_ref": f,
                         **{f"{k}_ok": float(match(p, r["answers"])) for k, p in
                            (("upper", u), ("closed", c), ("pisco", o), ("pisco_ref", f))},
                         **{f"{k}_bergen_ok": float(any(norm(a) in norm(p) for a in r["answers"])) for k, p in
                            (("upper", u), ("closed", c), ("pisco", o), ("pisco_ref", f))},
                         # substituted passages: how often the original (memorized) answer is given instead
                         **({f"{k}_leak": float(match(p, r["org_answers"])) for k, p in
                             (("upper", u), ("closed", c), ("pisco", o), ("pisco_ref", f))} if "org_answers" in r else {})})
        po, pr = [r["pisco_ok"] for r in recs], [r["pisco_ref_ok"] for r in recs]
        up = sum(1 for a, b in zip(pr, po) if a and not b); down = sum(1 for a, b in zip(pr, po) if b and not a)
        ks = "".join(f"  k{k} {sum(r[f'pisco_ref_k{k}_ok'] for r in recs) / len(recs):.3f}" for k in snaps)
        print(f"{len(recs)}/{len(rows)}  pisco {sum(po) / len(po):.3f}{ks}  k{args.steps} {sum(pr) / len(pr):.3f}  "
              f"(+{up}/-{down})  last loss {(loss.item() if args.steps else float('nan')):.4f}  {time.time() - t0:.0f}s", flush=True)

    mean = lambda xs: sum(xs) / len(xs) if xs else None
    summary = {k: mean([r[f"{k}_ok"] for r in recs]) for k in ("upper", "closed", "pisco", "pisco_ref")}
    summary.update({f"{k}_bergen": mean([r[f"{k}_bergen_ok"] for r in recs]) for k in ("upper", "closed", "pisco", "pisco_ref")})
    summary.update({f"pisco_ref_k{k}": mean([r[f"pisco_ref_k{k}_ok"] for r in recs]) for k in snaps})
    summary.update({f"pisco_ref_k{k}_bergen": mean([r[f"pisco_ref_k{k}_bergen_ok"] for r in recs]) for k in snaps})
    summary.update({f"base_rewrite_f1_{k}": mean(v) for k, v in f1.items()})
    if "pisco_leak" in recs[0]:
        summary.update({f"{k}_leak": mean([r[f"{k}_leak"] for r in recs]) for k in ("upper", "closed", "pisco", "pisco_ref")})
    out_dir = args.out_dir
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({**vars(args), "n_rows": len(recs), "sec_per_question": (time.time() - t0) / len(recs),
                   "metrics": summary}, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
