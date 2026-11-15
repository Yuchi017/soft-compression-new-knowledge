"""Is refinement fixing the questions at the reader's decision boundary? Teacher-forced log-probabilities of the QA
reader (the trained decoder with its adapter, exactly as in scripts/qa_eval.py) for the gold answer given the
compressed, unrefined vectors and the question. Per question:
  lp_gold : mean token log-probability of the best gold answer string (max over aliases)
  lp_org  : the same for the original, memorized answer (substituted sets only)
  margin  : lp_gold - lp_org
  rank1   : rank of the gold answer's first token among the vocabulary at the first answer position (best alias)
  ent1    : entropy (nats) of the reader's distribution at the first answer position (how certain it reads, whatever
            the answer)
--mem_dir reads precomputed (refined) vectors (scripts/refine_dump.py) instead of compressing, as in qa_eval.py.
Join with qa_eval outputs (with / without refinement) to compare right / fixed-by-refinement / still-wrong questions.

usage (ragtrain env): python scripts/reader_margin.py --ckpt <ckpt> --data data/processed/qca_swap_v2_test1000.jsonl --name swap2_sub
  refined: ... --name swap2_sub_refk10 --mem_dir <recon ckpt>/refined_k10/swap2_sub
out: <ckpt>/reader_margin/<name>.jsonl
"""
import argparse
import ast
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import Collator
from src.compress.model import CompressRAG


def as_list(x):
    x = ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    return x if isinstance(x, list) else [x]


@torch.no_grad()
def score(model, collate, tok, rows):
    """mean log-prob of each row's target, the first target token's rank and the entropy at that position"""
    batch = {k: v.cuda() for k, v in collate(rows).items()}
    mem = batch["mem"] if "mem" in batch else model.compress(batch["comp_ids"], batch["comp_mask"])
    model._use("decoder")
    logits = model.model(inputs_embeds=model.decoder_embeds(batch["dec_ids"], mem),
                         attention_mask=batch["dec_mask"]).logits.float()
    lp = torch.log_softmax(logits[:, :-1], -1)
    tgt = batch["labels"][:, 1:]
    out = []
    for b, r in enumerate(rows):
        n_ans = len(tok(r["target"], add_special_tokens=False).input_ids)
        pos = (tgt[b] != -100).nonzero().flatten()[:n_ans]
        t = tgt[b, pos]
        vals = lp[b, pos].gather(-1, t[:, None]).squeeze(-1)
        first = lp[b, pos[0]]
        rank = int((first > first[t[0]]).sum()) + 1
        ent = float(-(first.exp() * first).sum())
        out.append((float(vals.mean()), rank, ent))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--mem_dir", default=None, help="precomputed (refined) vectors of this data file")
    args = ap.parse_args()
    out_path = os.path.join(args.ckpt, "reader_margin", f"{args.name}.jsonl")
    if os.path.exists(out_path):
        print("exists", out_path)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    tok = model.tok
    mem_store = None
    if args.mem_dir:
        sys.path.insert(0, os.path.join(ROOT, "scripts"))
        from refine_dump import load_mem
        mem_store = load_mem(args.mem_dir)
    collate = Collator(model, "qa", for_generation=False, mem_store=mem_store)
    items = [json.loads(l) for l in open(args.data)]
    flat = []  # (item index, kind, row)
    for k, x in enumerate(items):
        sub = "sub_answers" in x
        gold = as_list(x["sub_answers"] if sub else x["answers"])
        org = as_list(x["org_answers"]) if sub else []
        base = {"id": x["id"], "question": x["question"], "context": x["context"], "answers": gold}
        for a in dict.fromkeys(a for a in gold if a):
            flat.append((k, "gold", {**base, "target": a}))
        for a in dict.fromkeys(a for a in org if a):
            flat.append((k, "org", {**base, "target": a}))
    res = [{"id": x["id"], "lp_gold": -1e9, "lp_org": None, "rank1": None, "ent1": None} for x in items]
    for i in range(0, len(flat), args.batch_size):
        chunk = flat[i:i + args.batch_size]
        for (k, kind, r), (m, rank, ent) in zip(chunk, score(model, collate, tok, [c[2] for c in chunk])):
            if kind == "gold" and m > res[k]["lp_gold"]:
                res[k]["lp_gold"], res[k]["rank1"], res[k]["ent1"] = m, rank, ent
            if kind == "org" and (res[k]["lp_org"] is None or m > res[k]["lp_org"]):
                res[k]["lp_org"] = m
    for r in res:
        r["margin"] = r["lp_gold"] - r["lp_org"] if r["lp_org"] is not None else None
    with open(out_path, "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in res)
    meta = {"ckpt": args.ckpt, "data": args.data, "mem_dir": args.mem_dir, "n": len(res)}
    json.dump(meta, open(out_path.replace(".jsonl", ".meta.json"), "w"), indent=1)
    print("wrote", out_path, len(res))


if __name__ == "__main__":
    main()
