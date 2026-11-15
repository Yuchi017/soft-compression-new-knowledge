"""Per-passage refinement of the compressed vectors (test-time optimization, Kuratov et al. ACL 2025 style).

Everything is frozen (compressor, connector, generator). For each passage only its n_mem vectors are optimized
with Adam on the reconstruction loss of the ORIGINAL generator ("Repeat the text above exactly."), starting from
  --init compressor : the compressor's output (amortized start)
  --init random     : Gaussian noise with the per-slot mean / std of compressor outputs (Kuratov-style start)
The stored representation stays n_mem vectors and no weight changes; only compression-time compute grows.

At each step in --steps the current vectors are probed:
  recon : original generator rewrites the passage -> token F1, entity recall (incl. CODE), answer_kept, exact copy
  qa0   : original generator answers the question from the vectors (zero-shot)
  qaC   : (--qa_ckpt) the QA-trained decoder of setup C answers from the same vectors
plus, once, the original generator answering from the raw passage (upper bound).
--qa_ckpt must come from --ckpt with the compressor frozen (setup C), so both share the same compressor.

usage (ragtrain env, val only while choosing lr / steps):
  python scripts/refine_eval.py --ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/step-1400 \
      --qa_ckpt ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_C_from1400/final --data data/processed/pisco_qca_val.jsonl \
      --n 100 --init compressor --steps 0,10,30,100,300 --name val100_comp
out: <ckpt>/refine_eval/<name>.jsonl (per passage x step), <name>.summary.json, <name>.loss.tsv
"""
import argparse
import contextlib
import json
import os
import random
import sys
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import TEMPLATE_KW, Collator, _pad, messages
from src.compress.model import CompressRAG
from src.compress.recon_metrics import entity_hits, recall, token_f1
from src.metrics import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="recon checkpoint (compressor); results go here")
    ap.add_argument("--qa_ckpt", default=None, help="setup-C checkpoint trained from --ckpt (adds the qaC probe)")
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--n", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--init", choices=["compressor", "random"], default="compressor")
    ap.add_argument("--steps", default="0,10,30,100,300", help="probe after these numbers of updates")
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    probe_at = sorted({int(s) for s in args.steps.split(",")})

    with open(args.data) as f:
        rows = [json.loads(l) for l in f]
    if args.n and args.n < len(rows):
        rows = random.Random(args.seed).sample(rows, args.n)
    swap = "sub_answers" in rows[0]  # qca_swap rows: "context" is the substituted passage, gold = sub_answers
    for r in rows:
        if swap:
            r["answers"] = r["sub_answers"]

    model = CompressRAG.load(args.qa_ckpt or args.ckpt).cuda().eval()
    if args.qa_ckpt:  # same compressor: setup C keeps compressor + connector frozen
        a, b = (torch.load(os.path.join(c, "connector.pt")) for c in (args.ckpt, args.qa_ckpt))
        assert all(torch.equal(a[k], b[k]) for k in a), "--qa_ckpt does not share the compressor of --ckpt"
    for p in model.parameters():
        p.requires_grad_(False)
    recon_train, recon_gen = Collator(model, "recon"), Collator(model, "recon", for_generation=True)
    qa_gen = Collator(model, "qa", for_generation=True)
    tok = model.tok
    stop = [tok.convert_tokens_to_ids("<|im_end|>"), model.model.config.eos_token_id]  # see CompressRAG.generate

    def original():
        """The original generator: decoder LoRA off (it is untrained, i.e. off anyway, in a recon checkpoint)."""
        model._use("decoder")
        return model.model.disable_adapter() if args.qa_ckpt else contextlib.nullcontext()

    def generate(b, mem, max_new_tokens, qa_decoder=False):
        ctx = contextlib.nullcontext() if qa_decoder else original()
        if qa_decoder:
            model._use("decoder")
        with ctx, torch.no_grad():
            out = model.model.generate(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem), attention_mask=b["dec_mask"],
                                       max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tok.pad_token_id,
                                       eos_token_id=stop)
        return [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    # per-slot statistics of compressor outputs, for the random start
    with torch.no_grad():
        b = recon_gen(rows[:args.batch_size])
        ref = model.compress(b["comp_ids"].cuda(), b["comp_mask"].cuda()).float()
    slot_mean, slot_std = ref.mean(0), ref.std(0).mean(-1, keepdim=True)

    probes = ["recon", "qa0"] + (["qaC"] if args.qa_ckpt else [])
    preds = defaultdict(lambda: defaultdict(list))
    loss_log = []
    gen = torch.Generator(device="cuda").manual_seed(args.seed)
    for i in range(0, len(rows), args.batch_size):
        chunk = rows[i:i + args.batch_size]
        tr = {k: v.cuda() for k, v in recon_train(chunk).items()}
        rg = {k: v.cuda() for k, v in recon_gen(chunk).items()}
        qg = {k: v.cuda() for k, v in qa_gen(chunk).items()}
        with torch.no_grad():
            mem0 = model.compress(tr["comp_ids"], tr["comp_mask"]).float()
        if args.init == "random":
            mem0 = slot_mean + slot_std * torch.randn(mem0.shape, device="cuda", generator=gen)
        mem = mem0.clone().requires_grad_(True)
        opt = torch.optim.Adam([mem], lr=args.lr)
        for step in range(probe_at[-1] + 1):
            if step in probe_at:
                m = mem.detach().to(torch.bfloat16)
                preds[step]["recon"] += generate(rg, m, 220)
                preds[step]["qa0"] += generate(qg, m, 32)
                if args.qa_ckpt:
                    preds[step]["qaC"] += generate(qg, m, 32, qa_decoder=True)
            if step == probe_at[-1]:
                break
            with original():
                loss = model.model(inputs_embeds=model.decoder_embeds(tr["dec_ids"], mem.to(torch.bfloat16)),
                                   attention_mask=tr["dec_mask"], labels=tr["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_log.append((i // args.batch_size, step, loss.item(), (mem - mem0).norm(dim=-1).mean().item()))
        print(f"batch {i // args.batch_size}: loss {loss_log[-1][2]:.4f}  drift {loss_log[-1][3]:.2f}", flush=True)

    text_qa = []  # upper bound: original generator reads the raw passage
    for i in range(0, len(rows), args.batch_size):
        prompts = [tok.apply_chat_template(messages("qa", r, r["context"])[:-1], add_generation_prompt=True, **TEMPLATE_KW)
                   for r in rows[i:i + args.batch_size]]
        ids = _pad(prompts, tok.pad_token_id, "left").cuda()
        mask = _pad([[1] * len(p) for p in prompts], 0, "left").cuda()
        with original(), torch.no_grad():
            out = model.model.generate(input_ids=ids, attention_mask=mask, max_new_tokens=32, do_sample=False,
                                       pad_token_id=tok.pad_token_id, eos_token_id=stop)[:, ids.size(1):]
        text_qa += [s.strip() for s in tok.batch_decode(out, skip_special_tokens=True)]

    out_dir = os.path.join(args.ckpt, "refine_eval")
    os.makedirs(out_dir, exist_ok=True)
    ok = lambda ps: [float(match(p, r["answers"])) for p, r in zip(ps, rows)]
    mean = lambda xs: sum(xs) / len(xs)
    summary = {"text_qa": mean(ok(text_qa))}
    leak = lambda ps: mean([float(match(p, r["org_answers"])) for p, r in zip(ps, rows)])  # original answer written back
    if swap:
        summary["text_qa_org_leak"] = leak(text_qa)
    with open(os.path.join(out_dir, f"{args.name}.jsonl"), "w") as f:
        for step in probe_at:
            rec = preds[step]["recon"]
            hits = entity_hits([r["context"] for r in rows], rec)
            allh = [x for h in hits for x in h]
            pooled = lambda keep: (lambda s: mean(s) if s else None)([k for lab, k in allh if keep(lab)])
            qa = {p: ok(preds[step][p]) for p in probes if p != "recon"}
            summary[f"step{step}"] = {
                "token_f1": mean([token_f1(p, r["context"]) for p, r in zip(rec, rows)]),
                "entity_recall": pooled(lambda l: True), "code_recall": pooled(lambda l: l == "CODE"),
                "answer_kept": mean(ok(rec)), "exact_recon": mean([float(p == r["context"].strip()) for p, r in zip(rec, rows)]),
                **{p: mean(v) for p, v in qa.items()},
                **({f"{p}_org_leak": leak(preds[step][p]) for p in qa} if swap else {})}
            for j, (r, h) in enumerate(zip(rows, hits)):
                f.write(json.dumps({"id": r.get("id"), "step": step, "context": r["context"], "rewrite": rec[j],
                                    "question": r["question"], "answers": r["answers"], "entity_recall": recall(h),
                                    "entities": h, "text_qa_pred": text_qa[j],
                                    **{f"{p}_pred": preds[step][p][j] for p in qa}, **{f"{p}_ok": v[j] for p, v in qa.items()}},
                                   ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, f"{args.name}.summary.json"), "w") as f:
        json.dump({**vars(args), "metrics": summary}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(out_dir, f"{args.name}.loss.tsv"), "w") as f:
        f.write("batch\tstep\tloss\tdrift\n" + "".join(f"{b}\t{s}\t{l:.5f}\t{d:.3f}\n" for b, s, l, d in loss_log))

    qa_cols = [p for p in probes if p != "recon"]
    qa_cols += [f"{p}_org_leak" for p in qa_cols] if swap else []
    print(f"{args.name}: qa from raw text = {summary['text_qa']:.3f}")
    print("step\tF1\tent\tcode\tans_kept\texact\t" + "\t".join(qa_cols))
    for step in probe_at:
        m = summary[f"step{step}"]
        print(f"{step}\t{m['token_f1']:.3f}\t{m['entity_recall']:.3f}\t{m['code_recall'] or 0:.3f}\t{m['answer_kept']:.3f}\t"
              f"{m['exact_recon']:.3f}\t" + "\t".join(f"{m[p]:.3f}" for p in qa_cols))


if __name__ == "__main__":
    main()
