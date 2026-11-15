"""Why does a reconstruction gradient help QA? (A + B of the 2026-11-11 study)

At the compressor's own output z0 of each test passage (PISCO-like, setup D), two gradients w.r.t. the 8 stored
vectors (flattened, 8 x 2560):
  g_QA  : of the reader's log-probability of the gold answer (decoder adapter on; teacher-forced, mean over answer
          tokens). The direction that helps this question most, locally. Uses the label: analysis only.
  g_rec : of minus the ORIGINAL generator's reconstruction loss (adapter off), the direction refinement's first step
          takes; split by the passage tokens it comes from:
            ans : tokens overlapping an occurrence of the gold answer in the passage
            ent : other entity tokens (spaCy entities + digit strings, recon_metrics.entity_spans)
            oth : all other passage tokens            (g_rec = g_ans + g_ent + g_oth; summed token losses)
Per question we store
  cos(g_x, g_QA) for x in rec / ans / ent / oth / random, and the norm share of each part in g_rec;
  for the actual K=10 refinement shift d = z_ref - z0 (stored dumps): cos(d, g_QA) and the first-order predicted
  change of the gold log-prob g_QA . d, to compare with the measured change (reader_margin conf_* files);
  share of g_QA, g_rec and d outside the top-256 passage subspace (basis from results/vec_probe/train_vectors.pt).
A summary groups questions by QA outcome (stay right / fixed / broken / stay wrong; qa_eval jsonl, unrefined vs
refk10) and reports Spearman correlations of the measured log-prob change with each per-question feature (B).

usage: CUDA_VISIBLE_DEVICES=1 python scripts/grad_align.py --set swap2_sub
out: results/grad_align/<set>.jsonl (per question), results/grad_align/<set>.summary.json
"""
import argparse
import json
import os
import re
import sys
from statistics import median

import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from refine_dump import load_mem
from reader_margin import as_list
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import entity_spans

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final"
DATA = {"qca_test": "data/processed/pisco_qca_test1000.jsonl", "swap2_sub": "data/processed/qca_swap_v2_test1000.jsonl",
        "webqa2n1000": "data/processed/webqa5v2_test1000.jsonl"}


def spearman(x, y):
    rk = lambda v: torch.tensor(v).argsort().argsort().float()
    a, b = rk(x), rk(y)
    a, b = a - a.mean(), b - b.mean()
    return round(float((a * b).sum() / (a.norm() * b.norm())), 3)


def token_groups(tok, context, answers):
    """per passage token: 0 = answer, 1 = other entity, 2 = other"""
    offs = tok(context, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    low = context.lower()
    ans_sp = [(m.start(), m.end()) for a in answers if a for m in re.finditer(re.escape(a.lower()), low)]
    ent_sp = [(s, e) for s, e, _ in entity_spans(context)]
    hit = lambda a, b, sp: any(a < e and s < b for s, e in sp)
    return [0 if hit(a, b, ans_sp) else 1 if hit(a, b, ent_sp) else 2 for a, b in offs]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(DATA))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--k", type=int, default=256)
    ap.add_argument("--out", default="results/grad_align")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    items = [json.loads(l) for l in open(DATA[args.set])][:args.n]
    rows = []
    for x in items:
        gold = as_list(x["sub_answers"] if "sub_answers" in x else x["answers"])
        tgt = next((a for a in gold if a and a.lower() in x["context"].lower()), gold[0])
        rows.append({"id": x["id"], "question": x["question"], "context": x["context"], "answers": gold, "target": tgt})

    model = CompressRAG.load(CK).cuda().eval()
    for p in model.parameters():
        p.requires_grad_(False)
    tok = model.tok
    col_qa, col_rec = Collator(model, "qa"), Collator(model, "recon")
    ref = load_mem(f"{CK}/refined_k10/{args.set}")
    V = torch.load("results/vec_probe/train_vectors.pt")["pisco"].float()
    B = []
    for s in range(V.shape[1]):
        C = V[:, s] - V[:, s].mean(0)
        B.append(torch.linalg.svd(C, full_matrices=False)[2][:args.k].T)
    B = torch.stack(B).cuda()                                                    # [8, d, k]
    out_share = lambda g: float(1 - torch.einsum("sd,sdk->sk", g, B).pow(2).sum() / g.pow(2).sum())
    gen = torch.Generator(device="cuda").manual_seed(0)

    res = []
    for i in range(0, len(rows), args.bs):
        chunk = rows[i:i + args.bs]
        bq = {k: v.cuda() for k, v in col_qa(chunk).items()}
        br = {k: v.cuda() for k, v in col_rec(chunk).items()}
        with torch.no_grad():
            z0 = model.compress(bq["comp_ids"], bq["comp_mask"]).float()
        model._use("decoder")
        # g_QA: reader log-prob of the target answer tokens (mean per question)
        z = z0.clone().requires_grad_(True)
        logits = model.model(inputs_embeds=model.decoder_embeds(bq["dec_ids"], z.to(torch.bfloat16)),
                             attention_mask=bq["dec_mask"]).logits.float()
        lp = torch.log_softmax(logits[:, :-1], -1)
        tg = bq["labels"][:, 1:]
        ans_lp = []
        for b, r in enumerate(chunk):
            n_ans = len(tok(r["target"], add_special_tokens=False).input_ids)
            pos = (tg[b] != -100).nonzero().flatten()[:n_ans]
            ans_lp.append(lp[b, pos].gather(-1, tg[b, pos][:, None]).mean())
        g_qa = torch.autograd.grad(torch.stack(ans_lp).sum(), z)[0]
        # g_rec by token group: original generator, minus summed token CE of each group
        z = z0.clone().requires_grad_(True)
        with model.model.disable_adapter():
            logits = model.model(inputs_embeds=model.decoder_embeds(br["dec_ids"], z.to(torch.bfloat16)),
                                 attention_mask=br["dec_mask"]).logits.float()
        tgt = br["labels"][:, 1:]
        ce = F.cross_entropy(logits[:, :-1].reshape(-1, logits.size(-1)), tgt.reshape(-1).clamp_min(0),
                             reduction="none").view(tgt.shape) * (tgt != -100)
        grp = torch.full_like(tgt, -1)
        for b, r in enumerate(chunk):
            g = token_groups(tok, r["context"], r["answers"])
            pos = (tgt[b] != -100).nonzero().flatten()
            n = min(len(g), len(pos))
            grp[b, pos[:n]] = torch.tensor(g[:n], device=grp.device)
        parts = []
        for k in range(3):
            loss = (ce * (grp == k)).sum()
            parts.append(-torch.autograd.grad(loss, z, retain_graph=k < 2)[0] if loss.requires_grad and loss.item() > 0
                         else torch.zeros_like(z))
        g_ans, g_ent, g_oth = parts
        g_rec = g_ans + g_ent + g_oth
        for b, r in enumerate(chunk):
            q = g_qa[b].flatten()
            cos = lambda g: float(F.cosine_similarity(g.flatten(), q, dim=0)) if g.norm() > 0 else None
            d = ref[r["id"]].cuda().float() - z0[b]
            rnd = torch.randn(q.shape, generator=gen, device="cuda")
            nr = g_rec[b].norm()
            res.append({"id": r["id"], "n_ans_tok": int((grp[b] == 0).sum()), "n_ent_tok": int((grp[b] == 1).sum()),
                        "cos_rec": cos(g_rec[b]), "cos_ans": cos(g_ans[b]), "cos_ent": cos(g_ent[b]),
                        "cos_oth": cos(g_oth[b]), "cos_rand": cos(rnd),
                        "share_ans": float(g_ans[b].norm() / nr), "share_ent": float(g_ent[b].norm() / nr),
                        "share_oth": float(g_oth[b].norm() / nr),
                        "cos_shift": cos(d), "pred_dlp": float((q * d.flatten()).sum()), "shift_rel": float(d.norm() / z0[b].norm()),
                        "out_qa": out_share(g_qa[b]), "out_rec": out_share(g_rec[b]), "out_shift": out_share(d),
                        "lp0": float(ans_lp[b])})
        print(f"{i + len(chunk)}/{len(rows)}", flush=True)

    # join with outcomes and measured log-prob change
    ld = lambda p: {r["id"]: r for r in map(json.loads, open(p))}
    qa0, qa1 = ld(f"{CK}/qa_eval/{args.set}.jsonl"), ld(f"{CK}/qa_eval/{args.set}_refk10.jsonl")
    m0, m1 = ld(f"{CK}/reader_margin/conf_{args.set}.jsonl"), ld(f"{CK}/reader_margin/conf_{args.set}_refk10.jsonl")
    for r in res:
        a, b = qa0[r["id"]]["match"], qa1[r["id"]]["match"]
        r["group"] = {(1, 1): "stay_right", (0, 1): "fixed", (1, 0): "broken", (0, 0): "stay_wrong"}[(int(a), int(b))]
        r["dlp"] = m1[r["id"]]["lp_gold"] - m0[r["id"]]["lp_gold"]
    with open(os.path.join(args.out, f"{args.set}.jsonl"), "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in res)
    keys = ["cos_rec", "cos_ans", "cos_ent", "cos_oth", "cos_rand", "share_ans", "share_ent", "share_oth", "cos_shift",
            "pred_dlp", "dlp", "shift_rel", "out_qa", "out_rec", "out_shift", "lp0"]
    med = lambda rs, k: (round(median([r[k] for r in rs if r[k] is not None]), 4) if any(r[k] is not None for r in rs) else None)
    summ = {"n": len(res), "all": {k: med(res, k) for k in keys}, "groups": {}}
    for g in ("stay_right", "fixed", "broken", "stay_wrong"):
        rs = [r for r in res if r["group"] == g]
        summ["groups"][g] = {"n": len(rs)} | {k: med(rs, k) for k in keys}
    has_ans = [r for r in res if r["n_ans_tok"] > 0]
    summ["answer_in_passage"] = len(has_ans)
    summ["spearman_dlp"] = {k: spearman([r[k] for r in has_ans], [r["dlp"] for r in has_ans])
                            for k in keys if k not in ("dlp",) and all(r[k] is not None for r in has_ans)}
    json.dump(summ, open(os.path.join(args.out, f"{args.set}.summary.json"), "w"), indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
