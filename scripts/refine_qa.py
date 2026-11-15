"""QA-targeted refinement (2026-11-11): the same per-passage refinement as refine_dump.py (PISCO-like start, K Adam
steps on the stored vectors only, every weight frozen), with other objectives than the original generator's
reconstruction loss:
  oracle   : reader CE of the TEST question's gold answer (uses the label: an upper bound, not a method)
  syn      : reader CE of the synthetic answers to the synthetic questions (scripts/qgen.py; index time, no labels)
  kl       : KL(teacher || reader) on the tokens of the synthetic answers, teacher = the original generator reading the
             RAW passage and the same question (reader behaves on the vectors as the generator does on the text)
  recon_kl : original-generator reconstruction loss + kl
Reader = the QA decoder (adapter on), as in qa_eval.py. Writes refine_dump-format shards for qa_eval.py --mem_dir.

usage: CUDA_VISIBLE_DEVICES=1 python scripts/refine_qa.py --set swap2_sub --mode kl
out: <ckpt>/refined_k10_qa_<mode>/<set>/
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from grad_align import CK, DATA
from reader_margin import as_list
from src.compress.data import Collator, SYSTEM, TEMPLATE_KW, _pad
from src.compress.model import CompressRAG


def answer_positions(labels):
    """per row: positions p (in logits[:, :-1] indexing) whose next token is a label"""
    tgt = labels[:, 1:]
    return [(tgt[b] != -100).nonzero().flatten() for b in range(len(tgt))], tgt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(DATA))
    ap.add_argument("--mode", required=True, choices=["oracle", "syn", "kl", "recon_kl"])
    ap.add_argument("--steps", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-2)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    out = f"{CK}/refined_k10_qa_{args.mode}/{args.set}"
    if os.path.exists(os.path.join(out, "meta.json")):
        print("done already", out)
        return
    items = [json.loads(l) for l in open(DATA[args.set])][:args.n]
    syn = {}
    if args.mode != "oracle":
        syn = {r["id"]: r["qa"] for r in map(json.loads, open(f"results/qgen/{args.set}.jsonl"))}

    model = CompressRAG.load(CK).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = model.tok
    col_qa, col_rec = Collator(model, "qa"), Collator(model, "recon")
    mems, t0, n_q = [], time.time(), []
    for i in range(0, len(items), args.bs):
        part = items[i:i + args.bs]
        base = [{"id": x["id"], "question": x["question"], "context": x["context"], "answers": ["-"]} for x in part]
        if args.mode == "oracle":
            pairs = []
            for k, x in enumerate(part):
                gold = as_list(x["sub_answers"] if "sub_answers" in x else x["answers"])
                pairs.append((k, x["question"], next((a for a in gold if a and a.lower() in x["context"].lower()), gold[0])))
        else:
            pairs = [(k, qa["q"], qa["a"]) for k, x in enumerate(part) for qa in syn.get(x["id"], [])]
        n_q += [sum(p[0] == k for p in pairs) for k in range(len(part))]
        comp = {k: v.cuda() for k, v in col_rec(base).items()}
        with torch.no_grad():
            z0 = model.compress(comp["comp_ids"], comp["comp_mask"]).float()
        z = z0.clone().requires_grad_(True)
        if not pairs and args.mode != "recon_kl":
            mems.append(z0.to(torch.bfloat16).cpu())
            continue
        qrows = [{**base[k], "question": q, "target": a} for k, q, a in pairs]
        bq = {k: v.cuda() for k, v in col_qa(qrows).items()} if pairs else None
        owner = torch.tensor([k for k, _, _ in pairs], device="cuda")
        teacher = None
        if args.mode in ("kl", "recon_kl") and pairs:  # teacher: original generator on the raw passage
            seqs, labs = [], []
            for r in qrows:
                msgs = [{"role": "system", "content": SYSTEM},
                        {"role": "user", "content": f"Background:\n{r['context']}\n\nQuestion: {r['question']}"},
                        {"role": "assistant", "content": r["target"]}]
                prompt = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, **TEMPLATE_KW)
                full = tok.apply_chat_template(msgs, **TEMPLATE_KW)
                seqs.append(full)
                labs.append([-100] * len(prompt) + full[len(prompt):])
            tid, tm, tl = _pad(seqs, tok.pad_token_id, "right").cuda(), _pad([[1] * len(s) for s in seqs], 0, "right").cuda(), \
                _pad(labs, -100, "right").cuda()
            with torch.no_grad(), model.model.disable_adapter():
                tlog = model.model(input_ids=tid, attention_mask=tm).logits.float()
            tpos, _ = answer_positions(tl)
            teacher = [torch.log_softmax(tlog[b, :-1][tpos[b]], -1) for b in range(len(qrows))]
            del tlog
        br = {k: v.cuda() for k, v in col_rec(base).items()} if args.mode == "recon_kl" else None
        opt = torch.optim.Adam([z], lr=args.lr)
        for _ in range(args.steps):
            loss = 0.0
            if pairs:
                model._use("decoder")
                logits = model.model(inputs_embeds=model.decoder_embeds(bq["dec_ids"], z[owner].to(torch.bfloat16)),
                                     attention_mask=bq["dec_mask"]).logits.float()
                spos, tgt = answer_positions(bq["labels"])
                per = []
                for b in range(len(qrows)):
                    slp = torch.log_softmax(logits[b, :-1][spos[b]], -1)
                    if teacher is None:
                        per.append(-slp.gather(-1, tgt[b, spos[b]][:, None]).mean())
                    else:
                        n = min(len(slp), len(teacher[b]))
                        per.append(F.kl_div(slp[:n], teacher[b][:n], log_target=True, reduction="batchmean"))
                loss = torch.stack(per).mean()
            if br is not None:
                model._use("decoder")
                with model.model.disable_adapter():
                    loss = loss + model.model(inputs_embeds=model.decoder_embeds(br["dec_ids"], z.to(torch.bfloat16)),
                                              attention_mask=br["dec_mask"], labels=br["labels"]).loss
            opt.zero_grad()
            loss.backward()
            opt.step()
        mems.append(z.detach().to(torch.bfloat16).cpu())
        if i % 160 == 0:
            print(f"{i + len(part)}/{len(items)} loss {float(loss):.3f} {time.time() - t0:.0f}s", flush=True)
    os.makedirs(out, exist_ok=True)
    torch.save({"ids": [x["id"] for x in items], "mem": torch.cat(mems), "loss": []}, os.path.join(out, "shard_00000.pt"))
    json.dump(vars(args) | {"ckpt": CK, "n_rows": len(items), "questions_per_passage": sum(n_q) / len(n_q),
                            "sec_per_passage": (time.time() - t0) / len(items)}, open(os.path.join(out, "meta.json"), "w"), indent=2)
    print("wrote", out, "sec/passage", (time.time() - t0) / len(items))


if __name__ == "__main__":
    main()
