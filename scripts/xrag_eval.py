"""xRAG (Hannibal046/xrag-7b) with and without refinement, top-1 passage, in BERGEN's xRAG protocol.

xRAG stores one token per passage: the SFR-Embedding-Mistral embedding of the passage (max 180 tokens, last-token
pool) mapped by a trained projector into the input space of a frozen Mistral-7B-Instruct-v0.2. Only the projector
is trained, so the generator is the original model.
Refinement (our recipe): start from the projected token, K Adam steps on the generator's reconstruction loss in
xRAG's own paraphrase-pretraining format ("[INST] Background: <xRAG> means the same as [/INST]" + passage + </s>),
everything frozen; the generator then answers from the refined token.
QA follows BERGEN (models/generators/llm_xrag.py): its xRAG template, greedy, max 100 new tokens, stop at the first
"\\n", "." or ","; metric M = normalized label is a substring of the normalized prediction (*_bergen_ok), and our
whole-word match (*_ok). BERGEN loads xRAG in 4-bit; we use bf16. Also: Mistral with the raw passage in place of the
token (upper bound) and with no passage (closed-book), same template; rewrite F1 before / after refinement.

usage (ragtrain env):
  CUDA_VISIBLE_DEVICES=1 python scripts/xrag_eval.py --data data/processed/bergen_kilt_nq.jsonl --n 1000 --steps 10 --name kilt_nq_n1000_k10
out: results/xrag_bergen/<name>.jsonl, <name>.summary.json
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import torch
from transformers import AutoModel, AutoTokenizer, MistralForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import token_f1
from src.metrics import match, norm

XRAG, SFR = "Hannibal046/xrag-7b", "Salesforce/SFR-Embedding-Mistral"
TOKEN = "<xRAG>"
# BERGEN's template, including the indentation of its triple-quoted string
QA_TEMPLATE = """[INST] Refer to the background document and answer the questions:

        Background: {document}

        Question: {question} [/INST] The answer is:"""
CLOSED_TEMPLATE = "[INST] Answer the questions:\n\n        Question: {question} [/INST] The answer is:"
RECON_PROMPT = "[INST] Background: " + TOKEN + " means the same as [/INST]"


def load_projector(path, hidden):
    """xRAG's mlp2x_gelu projector (retriever hidden -> LLM hidden) from the checkpoint shards."""
    proj = torch.nn.Sequential(torch.nn.Linear(hidden, hidden), torch.nn.GELU(), torch.nn.Linear(hidden, hidden))
    state = {}
    for shard in sorted(glob.glob(os.path.join(path, "pytorch_model*.bin"))):
        sd = torch.load(shard, map_location="cpu", weights_only=True)
        state.update({k[len("projector.projector."):]: v for k, v in sd.items() if k.startswith("projector.")})
    proj.load_state_dict(state)
    return proj


def cut(text):
    """BERGEN's stop sequences: keep the text up to and including the first newline, period or comma."""
    idx = [i for i in (text.find(s) for s in ("\n", ".", ",")) if i >= 0]
    return text[:min(idx) + 1] if idx else text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--max_new_tokens", type=int, default=100)
    ap.add_argument("--check", type=int, default=100, help="rewrite F1 on the first N passages")
    ap.add_argument("--no_text", action="store_true", help="skip the upper bound / closed-book")
    ap.add_argument("--snap", default="", help="also answer from the token after these step counts, e.g. 5,10,20")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "xrag_bergen"))
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.data)]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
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
        last = r["attention_mask"].sum(1) - 1  # right padding: last real token
        e = h[torch.arange(len(docs), device="cuda"), last] if rtok.padding_side == "right" else h[:, -1]
        return proj(e).float()

    def embeds(ids, z):
        x = emb(ids)
        return x.masked_scatter((ids == token_id).unsqueeze(-1), z.to(x.dtype))

    @torch.no_grad()
    def generate(prompts, z=None, max_new_tokens=None):
        enc = tok(prompts, return_tensors="pt", padding=True).to("cuda")
        kw = dict(attention_mask=enc["attention_mask"], max_new_tokens=max_new_tokens or args.max_new_tokens,
                  do_sample=False, pad_token_id=tok.pad_token_id)
        out = llm.generate(inputs_embeds=embeds(enc["input_ids"], z), **kw) if z is not None else \
            llm.generate(input_ids=enc["input_ids"], **kw)[:, enc["input_ids"].size(1):]
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    prompt_ids = tok(RECON_PROMPT)["input_ids"]  # with <s>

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

    snaps = sorted(int(x) for x in args.snap.split(",") if x)
    t0, recs, f1 = time.time(), [], {"start": [], "refined": []}
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        docs = [r["context"] for r in chunk]
        qa_prompts = [QA_TEMPLATE.format(document=TOKEN, question=r["question"]) for r in chunk]
        if args.no_text:
            upper = closed = [""] * len(chunk)
        else:
            upper = generate([QA_TEMPLATE.format(document=d, question=r["question"]) for d, r in zip(docs, chunk)])
            closed = generate([CLOSED_TEMPLATE.format(question=r["question"]) for r in chunk])
        z0 = encode(docs)
        orig = generate(qa_prompts, z0)
        ids, mask, labels = recon_batch(docs)
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=args.lr)
        loss, snap_ans = None, {}
        for step in range(1, args.steps + 1):
            loss = llm(inputs_embeds=embeds(ids, z), attention_mask=mask, labels=labels).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step in snaps:
                snap_ans[step] = generate(qa_prompts, z.detach())
        z = z.detach()
        refined = generate(qa_prompts, z)
        if i < args.check:
            for key, v in (("start", z0), ("refined", z)):
                f1[key] += [token_f1(p, d) for p, d in zip(generate([RECON_PROMPT] * len(chunk), v, 220), docs)]
        for j, (r, u, c, o, f) in enumerate(zip(chunk, upper, closed, orig, refined)):
            preds = {"upper": cut(u), "closed": cut(c), "xrag": cut(o), "xrag_ref": cut(f),
                     **{f"xrag_ref_k{k}": cut(a[j]) for k, a in snap_ans.items()}}
            recs.append({"id": r["id"], "question": r["question"], "answers": r["answers"],
                         **{k: p for k, p in preds.items()}, "xrag_raw": o, "xrag_ref_raw": f,
                         **{f"{k}_ok": float(match(p, r["answers"])) for k, p in preds.items()},
                         **{f"{k}_bergen_ok": float(any(norm(a) in norm(p) for a in r["answers"]))
                            for k, p in preds.items()},
                         **({f"{k}_leak": float(match(p, r["org_answers"])) for k, p in preds.items()}
                            if "org_answers" in r else {})})
        po, pr = [r["xrag_bergen_ok"] for r in recs], [r["xrag_ref_bergen_ok"] for r in recs]
        up = sum(1 for a, b in zip(pr, po) if a and not b); down = sum(1 for a, b in zip(pr, po) if b and not a)
        print(f"{len(recs)}/{len(rows)}  xrag {sum(po) / len(po):.3f}  k{args.steps} {sum(pr) / len(pr):.3f}  "
              f"(+{up}/-{down})  last loss {loss.item() if loss is not None else float('nan'):.4f}  "
              f"{time.time() - t0:.0f}s", flush=True)

    mean = lambda xs: sum(xs) / len(xs) if xs else None
    keys = ("upper", "closed", "xrag", "xrag_ref") + tuple(f"xrag_ref_k{k}" for k in snaps)
    summary = {**{f"{k}_bergen": mean([r[f"{k}_bergen_ok"] for r in recs]) for k in keys},
               **{f"{k}_match": mean([r[f"{k}_ok"] for r in recs]) for k in keys},
               **{f"rewrite_f1_{k}": mean(v) for k, v in f1.items()}}
    if "xrag_leak" in recs[0]:
        summary.update({f"{k}_leak": mean([r[f"{k}_leak"] for r in recs]) for k in keys})
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.name}.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    with open(os.path.join(args.out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({**vars(args), "n_rows": len(recs), "sec_per_question": (time.time() - t0) / len(recs),
                   "metrics": summary}, f, indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
