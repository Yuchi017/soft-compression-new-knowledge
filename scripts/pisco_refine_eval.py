"""Per-passage refinement of PISCO's compressed vectors (same method as scripts/refine_eval.py, other backbone).

PISCO (naver/pisco-mistral): Mistral-7B-Instruct-v0.2, compressor = encoder LoRA, decoder = QA-trained LoRA,
128-token passages -> 8 vectors (same count as our Qwen setup). Everything stays frozen; for each passage only its
8 vectors are optimized with Adam on PISCO's own decoder reconstructing the passage (PISCO has no untrained
"original generator" reading its vectors, so the deployed decoder gives the loss). Prompt = PISCO's own
Background/Question template with the instruction in place of the question (as in old/code/scripts/probe_reconstruct.py).

Probes at each step in --steps:
  recon : decoder rewrites the passage -> token F1, entity recall, answer_kept, exact copy
  qa    : decoder answers the question (PISCO's own generate_from_compressed_documents_and_questions)
plus, once, the uncompressed upper bound: Mistral-7B-Instruct (adapters off) reads the raw passage in PISCO's template.

NOTE: pisco_qca_* (incl. qca_swap) are PISCO's own TRAINING questions -> fine for choosing K / lr, but final PISCO
numbers must come from data/processed/nq.jsonl (NQ dev) and triviaqa_test.jsonl (KILT dev).

usage (ragc env, transformers 4.48 for PISCO's remote code):
  CUDA_VISIBLE_DEVICES=1 ~/miniconda3/envs/ragc/bin/python scripts/pisco_refine_eval.py \
      --data data/processed/pisco_qca_val.jsonl --n 100 --steps 0,10,30,100 --name val100
out: results/pisco_refine/<name>.jsonl (per passage x step), <name>.summary.json, <name>.loss.tsv
"""
import argparse
import json
import os
import random
import sys
import time
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import entity_hits, recall, token_f1
from src.metrics import match
from src.models import load_model

INSTRUCTION = "Repeat the background document word for word."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--field", default="context", help="passage field (nq.jsonl: passage; qca_swap: context / org_context)")
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", default="0,10,30,100", help="probe after these numbers of updates")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--max_target", type=int, default=192, help="max reconstruction target tokens")
    args = ap.parse_args()
    probe_at = sorted({int(s) for s in args.steps.split(",")})

    with open(args.data) as f:
        rows = [json.loads(l) for l in f]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    swap = "sub_answers" in rows[0]
    for r in rows:
        r["doc"] = r[args.field] if args.field in r else r.get("passage", r.get("context"))
        if swap:
            r["answers"] = r["org_answers"] if args.field == "org_context" else r["sub_answers"]

    model = load_model("pisco")
    for p in model.parameters():
        p.requires_grad_(False)
    model.generation_top_k = 1
    tok, dec = model.decoder_tokenizer, model.decoder
    mem_ids = model.decoder_tokenizer.mem_token_ids_pt.cuda()
    emb_layer = dec.get_input_embeddings()

    prompt_ids = tok(model.blend_prompt_and_memory_tokens(INSTRUCTION), add_special_tokens=False)["input_ids"]

    def recon_batch(docs):
        """Right-padded teacher-forcing batch: PISCO prompt (with MEM slots) + passage + </s>; loss on the passage."""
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
        return ids, mask, labels

    def recon_loss(ids, mask, labels, mem):
        x = emb_layer(ids)
        x = x.masked_scatter(torch.isin(ids, mem_ids).unsqueeze(-1), mem.to(x.dtype).reshape(-1, x.size(-1)))
        return dec(inputs_embeds=x, attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def generate(questions, mem, max_new_tokens):
        out = model.generate_from_compressed_documents_and_questions(
            questions=questions, compressed_documents=mem.to(torch.bfloat16), max_new_tokens=max_new_tokens)
        return [s.strip() for s in out]

    @torch.no_grad()
    def text_qa(chunk):
        """Upper bound: the base decoder (all adapters off) reads the raw passage in PISCO's prompt."""
        prompts = [model.blend_prompt_and_memory_tokens(r["question"]).replace(
            "".join(tok.mem_tokens) + tok.sep_token, r["doc"]) for r in chunk]
        enc = tok(prompts, return_tensors="pt", padding="longest", add_special_tokens=False).to("cuda")
        dec.disable_adapters()  # transformers-native PEFT integration (not a PeftModel)
        try:
            out = dec.generate(**enc, generation_config=model.generation_config, max_new_tokens=32)
        finally:
            dec.enable_adapters()
        return [s.strip() for s in tok.batch_decode(out[:, enc["input_ids"].size(1):], skip_special_tokens=True)]

    raw_qa = []
    for i in range(0, len(rows), args.batch_size):
        raw_qa += text_qa(rows[i:i + args.batch_size])
    if "decoder_adapter" in model.adapter_keys:
        dec.set_adapter("decoder_adapter")
    preds = defaultdict(lambda: defaultdict(list))
    loss_log = []
    t0 = time.time()
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        docs = [r["doc"] for r in chunk]
        with torch.no_grad():
            mem0 = model.compress_documents(docs).float()
        if "decoder_adapter" in model.adapter_keys:
            dec.set_adapter("decoder_adapter")  # compress_documents switches to the encoder adapter
        ids, mask, labels = recon_batch(docs)
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        for step in range(probe_at[-1] + 1):
            if step in probe_at:
                m = mem.detach()
                preds[step]["recon"] += generate([INSTRUCTION] * len(chunk), m, 220)
                preds[step]["qa"] += generate([r["question"] for r in chunk], m, 32)
            if step == probe_at[-1]:
                break
            loss = recon_loss(ids, mask, labels, mem)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_log.append((i // args.batch_size, step, loss.item(), (mem - mem0).norm(dim=-1).mean().item()))
        print(f"batch {i // args.batch_size}: loss {loss_log[-1][2] if loss_log else float('nan'):.4f}  "
              f"drift {loss_log[-1][3] if loss_log else 0:.2f}  {time.time() - t0:.0f}s", flush=True)

    out_dir = os.path.join(ROOT, "results", "pisco_refine")
    os.makedirs(out_dir, exist_ok=True)
    ok = lambda ps: [float(match(p, r["answers"])) for p, r in zip(ps, rows)]
    mean = lambda xs: sum(xs) / len(xs)
    leak = lambda ps: mean([float(match(p, r["org_answers"])) for p, r in zip(ps, rows)])
    summary = {"text_qa": mean(ok(raw_qa)), **({"text_qa_org_leak": leak(raw_qa)} if swap and args.field != "org_context" else {})}
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for step in probe_at:
            rec, qa = preds[step]["recon"], preds[step]["qa"]
            hits = entity_hits([r["doc"] for r in rows], rec)
            allh = [x for h in hits for x in h]
            qok = ok(qa)
            summary[f"step{step}"] = {
                "token_f1": mean([token_f1(p, r["doc"]) for p, r in zip(rec, rows)]),
                "entity_recall": mean([k for _, k in allh]) if allh else None,
                "answer_kept": mean(ok(rec)), "exact_recon": mean([float(p == r["doc"].strip()) for p, r in zip(rec, rows)]),
                "qa": mean(qok), **({"qa_org_leak": leak(qa)} if swap and args.field != "org_context" else {})}
            for j, (r, h) in enumerate(zip(rows, hits)):
                f.write(json.dumps({"id": r.get("id"), "step": step, "context": r["doc"], "rewrite": rec[j],
                                    "question": r["question"], "answers": r["answers"], "entity_recall": recall(h),
                                    "qa_pred": qa[j], "qa_ok": qok[j], "text_qa_pred": raw_qa[j]}, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({**vars(args), "sec_per_passage_all_probes": (time.time() - t0) / len(rows), "metrics": summary}, f, indent=2)
    with open(os.path.join(out_dir, f"{args.name}.loss.tsv"), "w") as f:
        f.write("batch\tstep\tloss\tdrift\n" + "".join(f"{b}\t{s}\t{l:.5f}\t{d:.3f}\n" for b, s, l, d in loss_log))

    print(f"{args.name}: n={len(rows)}  qa from raw text (base Mistral) = {summary['text_qa']:.3f}")
    print("step\tF1\tent\tans_kept\texact\tqa" + ("\tleak" if "qa_org_leak" in summary[f"step{probe_at[0]}"] else ""))
    for step in probe_at:
        m = summary[f"step{step}"]
        print(f"{step}\t{m['token_f1']:.3f}\t{m['entity_recall'] or 0:.3f}\t{m['answer_kept']:.3f}\t{m['exact_recon']:.3f}\t"
              f"{m['qa']:.3f}" + (f"\t{m['qa_org_leak']:.3f}" if "qa_org_leak" in m else ""))


if __name__ == "__main__":
    main()
