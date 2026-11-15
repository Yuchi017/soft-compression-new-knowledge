"""ICAE v2 (sggetao/icae, Mistral-7B-Instruct-v0.2) with and without refinement.

ICAE compresses an input of up to 512 tokens into 128 memory slots with a LoRA encoder (r=512, alpha=32, on the
backbone's default LoRA targets); the decoder is the backbone with the LoRA switched off. We rebuild the model from
the released safetensors (LoRA weights + memory_token_embed) following code/icae_v2/modeling_icae_multi_span.py and
fine_tuned_inference.py (the released scripts need flash-attn):
  ids: vocab 32000 (+1 pad) = 32001; memory tokens 32001..32128; AE = 32129, LM = 32130, FT = 32131, embedded by
  memory_token_embed[id - 32001]
  compress : [BOS + text (<= 512 tokens)] + 128 memory tokens -> encoder last hidden states at the memory positions
  QA (fine-tuned ckpt): [BOS, "[INST]"] + slots + [FT] + question + ["[/INST]"], greedy, decoder = LoRA off
  reconstruction (pretraining objective): slots + [AE] -> text + EOS
Input: data/processed/icae_<set>.jsonl (scripts/build_icae_sets.py): the gold passage among distractors,
concatenated (newline) and truncated to 512 tokens, i.e. ~4x compression.
Refinement (our recipe): start from the slots, K Adam steps on the decoder's reconstruction loss (AE prompt, LoRA
off, everything frozen); the decoder then answers from the refined slots. Raw text upper bound: the same decoder with
the concatenated passages in place of the slots ("[INST] text\\n question [/INST]"); closed-book: question only.
Metrics: our whole-word match (*_ok), BERGEN's substring metric (*_bergen_ok), leak (org_answers) where present.

usage (ragtrain env): CUDA_VISIBLE_DEVICES=1 python scripts/icae_eval.py --set webqa --n 200 --steps 50 --snap 10,20 --lr 1e-2 --name webqa200_lr1e-2
out: results/icae/<name>.jsonl, <name>.summary.json
"""
import argparse
import json
import math
import os
import random
import sys
import time

import torch
from huggingface_hub import hf_hub_download
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import token_f1
from src.metrics import match, norm

BASE, REPO = "mistralai/Mistral-7B-Instruct-v0.2", "sggetao/icae"
MEM, VOCAB = 128, 32001
AE, FT = VOCAB + MEM, VOCAB + MEM + 2
INST_L, INST_R = [1, 733, 16289, 28793], [733, 28748, 16289, 28793]  # "<s>[INST]", "[/INST]" (Mistral ids, as released)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=["swap", "swaporg", "nqswap", "fresh", "webqa"])
    ap.add_argument("--name", required=True)
    ap.add_argument("--ckpt", default="mistral_7b_ft_icae.safetensors")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--ids_from", default=None, help="keep only the questions whose id is in this jsonl (e.g. the tuning set)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=50)
    ap.add_argument("--snap", default="", help="also answer after these step counts, e.g. 10,20")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--max_len", type=int, default=512)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--check", type=int, default=50, help="rewrite F1 on the first N inputs")
    ap.add_argument("--no_text", action="store_true", help="skip raw-text upper bound / closed-book")
    ap.add_argument("--out_dir", default=os.path.join(ROOT, "results", "icae"))
    args = ap.parse_args()
    snaps = sorted(int(x) for x in args.snap.split(",") if x)

    rows = [json.loads(l) for l in open(os.path.join(ROOT, "data/processed", f"icae_{args.set}.jsonl"))]
    if args.ids_from:
        keep = {json.loads(l)["id"] for l in open(os.path.join(ROOT, args.ids_from))}
        rows = [r for r in rows if r["id"] in keep]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = AutoModelForCausalLM.from_pretrained(BASE, dtype=torch.bfloat16, attn_implementation="sdpa")
    model = get_peft_model(model, LoraConfig(r=512, lora_alpha=32, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    state = load_file(hf_hub_download(REPO, args.ckpt))
    mem_embed = torch.nn.Embedding(MEM + 3, model.config.hidden_size)
    mem_embed.weight.data.copy_(state.pop("memory_token_embed.weight"))
    lora = {k[len("icae."):]: v for k, v in state.items()}
    missing, unexpected = model.load_state_dict(lora, strict=False)
    assert not unexpected, unexpected[:5]
    assert not [k for k in missing if "lora" in k], [k for k in missing if "lora" in k][:5]
    model = model.cuda().eval()
    mem_embed = mem_embed.to(torch.bfloat16).cuda()
    for p in list(model.parameters()) + list(mem_embed.parameters()):
        p.requires_grad_(False)
    emb = model.get_base_model().get_input_embeddings()

    def E(ids):
        """Embeddings of a list of ids, special ids (>= VOCAB) from memory_token_embed."""
        t = torch.tensor(ids, device="cuda")
        out = emb(t.clamp(max=VOCAB - 2))
        sp = t >= VOCAB
        if sp.any():
            out[sp] = mem_embed(t[sp] - VOCAB)
        return out

    def text_of(r):
        ids = tok("\n".join(r["contexts"]), add_special_tokens=False)["input_ids"][:args.max_len - 1]
        return ids

    @torch.no_grad()
    def compress(ids):
        x = torch.cat([E([1] + ids), mem_embed(torch.arange(MEM, device="cuda"))])[None]
        h = model(inputs_embeds=x, output_hidden_states=True).hidden_states[-1][0]
        return h[-MEM:].float()

    def pad_left(seqs):
        L = max(s.size(0) for s in seqs)
        x = torch.zeros(len(seqs), L, seqs[0].size(1), dtype=torch.bfloat16, device="cuda")
        m = torch.zeros(len(seqs), L, dtype=torch.long, device="cuda")
        for i, s in enumerate(seqs):
            x[i, L - s.size(0):] = s
            m[i, L - s.size(0):] = 1
        return x, m

    @torch.no_grad()
    def decode(seqs, max_new):
        x, m = pad_left(seqs)
        with model.disable_adapter():
            out = model.generate(inputs_embeds=x, attention_mask=m, max_new_tokens=max_new, do_sample=False,
                                 pad_token_id=2, eos_token_id=2)
        return [tok.decode([t for t in o if t < VOCAB - 1], skip_special_tokens=True).strip() for o in out]

    def qa_input(r, slots):
        q = tok(r["question"], add_special_tokens=False)["input_ids"]
        return torch.cat([E(INST_L), slots.to(torch.bfloat16), E([FT] + q + INST_R)])

    def text_input(r, ids):
        q = tok(r["question"], add_special_tokens=False)["input_ids"]
        nl = tok("\n", add_special_tokens=False)["input_ids"][-1:]
        return E(INST_L + (ids + nl if ids is not None else []) + q + INST_R)

    def recon_loss(slots, targets):
        """Mean per-token reconstruction loss of each input: slots + [AE] -> text + EOS (decoder, LoRA off)."""
        seqs, labs = [], []
        for z, t in zip(slots, targets):
            tgt = t + [2]
            seqs.append(torch.cat([z.to(torch.bfloat16), E([AE] + tgt)]))
            labs.append([-100] * (MEM + 1) + tgt)
        L = max(s.size(0) for s in seqs)
        x = torch.zeros(len(seqs), L, seqs[0].size(1), dtype=torch.bfloat16, device="cuda")
        m = torch.zeros(len(seqs), L, dtype=torch.long, device="cuda")
        lab = torch.full((len(seqs), L), -100, dtype=torch.long, device="cuda")
        for i, (s, l) in enumerate(zip(seqs, labs)):
            x[i, :s.size(0)] = s
            m[i, :s.size(0)] = 1
            lab[i, :len(l)] = torch.tensor(l, device="cuda")
        with model.disable_adapter():
            logits = model(inputs_embeds=x, attention_mask=m).logits[:, :-1].float()
        ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), lab[:, 1:], ignore_index=-100, reduction="none")
        return ce.sum(1) / (lab[:, 1:] != -100).sum(1)

    def score(pred, r):
        rec = {"ok": float(match(pred, r["answers"])),
               "bergen_ok": float(any(norm(a) in norm(pred) for a in r["answers"]))}
        if r.get("org_answers"):
            rec["leak"] = float(match(pred, r["org_answers"]))
        return rec

    t0, recs = time.time(), []
    f1 = {"start": [], "refined": []}
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        ids = [text_of(r) for r in chunk]
        z0 = torch.stack([compress(x) for x in ids])
        if i == 0:
            print(f"slot norm {z0.norm(dim=-1).mean():.2f} (coord std {z0.std():.4f}); token embedding norm "
                  f"{emb.weight.float().norm(dim=-1).mean():.3f}; input tokens {[len(x) + 1 for x in ids]}", flush=True)
        res = [{"id": r["id"], "question": r["question"], "answers": r["answers"]} for r in chunk]
        if not args.no_text:
            for name, inp in (("upper", [text_input(r, x) for r, x in zip(chunk, ids)]),
                              ("closed", [text_input(r, None) for r in chunk])):
                for rr, p, r in zip(res, decode(inp, args.max_new_tokens), chunk):
                    rr[name] = p
                    rr.update({f"{name}_{k}": v for k, v in score(p, r).items()})

        def answer(tag, z):
            for rr, p, r in zip(res, decode([qa_input(r, s) for r, s in zip(chunk, z)], args.max_new_tokens), chunk):
                rr[tag] = p
                rr.update({f"{tag}_{k}": v for k, v in score(p, r).items()})

        answer("icae", z0)
        z = z0.clone().requires_grad_(True)
        opt = torch.optim.Adam([z], lr=args.lr)
        losses = []
        for step in range(1, args.steps + 1):
            loss = recon_loss(z, ids)
            if step == 1:
                losses.append(loss.mean().item())
            opt.zero_grad()
            loss.mean().backward()
            opt.step()
            if step in snaps:
                answer(f"icae_ref_k{step}", z.detach())
        with torch.no_grad():
            losses.append(recon_loss(z, ids).mean().item())
        answer("icae_ref", z.detach())
        if len(f1["start"]) < args.check:
            for tag, zz in (("start", z0), ("refined", z.detach())):
                outs = decode([torch.cat([s.to(torch.bfloat16), E([AE])]) for s in zz], args.max_len + 8)
                f1[tag] += [token_f1(o, tok.decode(x)) for o, x in zip(outs, ids)]
        for rr in res:
            rr["recon_loss"] = losses
        recs += res
        n = len(recs)
        m = lambda k: sum(r[k] for r in recs) / n
        print(f"{n}/{len(rows)}  icae {m('icae_bergen_ok'):.3f}  ref {m('icae_ref_bergen_ok'):.3f}"
              + (f"  raw {m('upper_bergen_ok'):.3f}" if not args.no_text else "")
              + f"  loss {losses[0]:.3f}->{losses[-1]:.3f}  {time.time() - t0:.0f}s", flush=True)

    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, f"{args.name}.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in recs)
    n = len(recs)
    keys = [k for k in recs[0] if k.endswith(("_ok", "_leak")) or k.endswith("leak")]
    summary = {k: sum(r[k] for r in recs if k in r) / n for k in keys}
    summary.update({f"rewrite_f1_{k}": sum(v) / len(v) for k, v in f1.items() if v})
    json.dump({"args": vars(args), **summary}, open(os.path.join(args.out_dir, f"{args.name}.summary.json"), "w"), indent=2)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
