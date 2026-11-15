"""Per-passage reconstruction signal of the start and the refined vectors, for joining with the reader's change
(scripts/reader_margin.py). The original generator (decoder of a reconstruction checkpoint, whose adapter is
untrained), teacher-forced on the passage given the vectors:
  ce_*   : mean token cross-entropy of the passage (the reconstruction loss refinement minimizes)
  ans_*  : mean log-probability of the gold answer's tokens inside the passage (None if the answer is not found)
  org_*  : (substituted sets) the same for the ORIGINAL answer in the original passage, from the same vectors
* = start (the reader's compressor, --start_ckpt) or ref (--mem_dir, scripts/refine_dump.py).

usage (ragtrain env):
  python scripts/recon_signal.py --gen_ckpt <recon/step-1400> --start_ckpt <reader ckpt> --mem_dir <refined_k10/set> \
      --data <set jsonl> --name <name> [--swap]
out: results/recon_signal/<name>.jsonl
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from answer_signal import answer_positions
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def as_list(x):
    return x if isinstance(x, list) else [x]


@torch.no_grad()
def signal(gen, collate, tok, rows, mem, field, ans_field):
    """(passage CE, answer mean log-prob or None) per row, given vectors `mem`"""
    rs = [{**r, "context": r[field]} for r in rows]
    b = {k: t.cuda() for k, t in collate(rs).items()}
    gen._use("decoder")
    logits = gen.model(inputs_embeds=gen.decoder_embeds(b["dec_ids"], mem), attention_mask=b["dec_mask"]).logits.float()
    logp = torch.log_softmax(logits[:, :-1], -1).gather(-1, b["dec_ids"][:, 1:, None])[..., 0]
    sup = b["labels"][:, 1:] != -100
    out = []
    for j, r in enumerate(rs):
        ce = float(-(logp[j][sup[j]]).mean())
        start = int((b["labels"][j] != -100).nonzero()[0])  # first passage token
        ans = next((a for a in as_list(r[ans_field]) if a), None)
        pos = answer_positions(tok, r["context"], ans) if ans else None
        out.append((ce, None if pos is None else sum(float(logp[j, start + p - 1]) for p in pos) / len(pos)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gen_ckpt", required=True, help="reconstruction checkpoint (original generator)")
    ap.add_argument("--start_ckpt", required=True, help="checkpoint whose compressor gives the start vectors")
    ap.add_argument("--mem_dir", required=True, help="refined vectors of this data file")
    ap.add_argument("--data", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()
    out_path = os.path.join(ROOT, "results", "recon_signal", f"{args.name}.jsonl")
    if os.path.exists(out_path):
        print("exists", out_path)
        return
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    rows = load_rows(args.data)
    gen = CompressRAG.load(args.gen_ckpt).cuda().eval()
    start = gen if os.path.abspath(args.start_ckpt) == os.path.abspath(args.gen_ckpt) else \
        CompressRAG.load(args.start_ckpt).cuda().eval()
    tok = gen.tok
    collate, comp_collate = Collator(gen, "recon"), Collator(start, "recon")
    store = load_mem(args.mem_dir)
    variants = [("", "context", "sub_answers" if args.swap else "answers")]
    if args.swap:
        variants.append(("org_", "org_context", "org_answers"))
    with open(out_path, "w") as f:
        for i in range(0, len(rows), args.batch_size):
            part = rows[i:i + args.batch_size]
            with torch.no_grad():
                cb = {k: t.cuda() for k, t in comp_collate(part).items()}
                mem0 = start.compress(cb["comp_ids"], cb["comp_mask"])
            mem1 = torch.stack([store[r["id"]] for r in part]).cuda().to(mem0.dtype)
            res = [{"id": r["id"]} for r in part]
            for pre, field, ans_field in variants:
                for tag, mem in (("start", mem0), ("ref", mem1)):
                    for d, (ce, ans) in zip(res, signal(gen, collate, tok, part, mem, field, ans_field)):
                        if not pre:
                            d[f"ce_{tag}"] = ce
                        d[f"{pre or 'ans_'}{tag}"] = ans
            f.writelines(json.dumps(d) + "\n" for d in res)
    print("wrote", out_path, len(rows))


if __name__ == "__main__":
    main()
