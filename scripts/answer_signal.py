"""How strongly do the refined vectors encode the answer, along the K trajectory? (Frozen-Comp K sweep stores.)

For each K snapshot of scripts/refine_ksweep.py, the original generator (recon checkpoint, teacher forcing) gives the
mean log-probability of the answer's tokens inside the passage. Swap-Sub rows also get the same quantity for the
ORIGINAL answer in the original passage (org_context) from the same vectors, i.e. how much the vectors still
support the memorized answer; margin = log p(substituted answer) - log p(original answer).

usage (ragtrain env):
  python scripts/answer_signal.py --ckpt <recon/step-1400> --ksweep <ksweep/swap2_sub200> --data <test200> [--swap]
out: <ksweep>/answer_signal.json
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG


def answer_positions(tok, context, answer):
    """Token indices (within the passage's tokens) overlapping the first occurrence of `answer`, or None."""
    a = context.lower().find(answer.lower())
    if a < 0:
        return None
    b = a + len(answer)
    offs = tok(context, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]
    idx = [i for i, (s, e) in enumerate(offs) if s < b and a < e]
    return idx or None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ksweep", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--swap", action="store_true")
    ap.add_argument("--batch_size", type=int, default=16)
    args = ap.parse_args()

    rows = load_rows(args.data)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    tok = model.tok
    collate = Collator(model, "recon")
    variants = [("sub", "context", "sub_answers" if args.swap else "answers")]
    if args.swap:
        variants.append(("org", "org_context", "org_answers"))
    ks = sorted(int(d[1:]) for d in os.listdir(args.ksweep) if d.startswith("k") and d[1:].isdigit())
    out = {}
    for k in ks:
        store = load_mem(os.path.join(args.ksweep, f"k{k}"))
        per = {v: [] for v, _, _ in variants}
        for i in range(0, len(rows), args.batch_size):
            part = rows[i:i + args.batch_size]
            mem = torch.stack([store[r["id"]] for r in part]).cuda()
            for v, field, ans_field in variants:
                rs = [{**r, "context": r[field]} for r in part]
                b = {kk: t.cuda() for kk, t in collate(rs).items()}
                with torch.no_grad():
                    model._use("decoder")
                    logits = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], mem),
                                         attention_mask=b["dec_mask"]).logits.float()
                logp = torch.log_softmax(logits[:, :-1], -1).gather(-1, b["dec_ids"][:, 1:, None])[..., 0]
                for j, r in enumerate(rs):
                    pos = answer_positions(tok, r["context"], r[ans_field][0])
                    start = (b["labels"][j] != -100).nonzero()[0].item()  # first passage token
                    if pos is None:
                        per[v].append(None)
                        continue
                    per[v].append(sum(logp[j, start + p - 1].item() for p in pos) / len(pos))
        res = {}
        for v in per:
            vals = [x for x in per[v] if x is not None]
            res[f"logp_{v}"] = sum(vals) / len(vals)
        if args.swap:
            both = [(s, o) for s, o in zip(per["sub"], per["org"]) if s is not None and o is not None]
            res["margin"] = sum(s - o for s, o in both) / len(both)
        out[k] = res
        print(f"K={k}: " + "  ".join(f"{a} {b:.3f}" for a, b in res.items()), flush=True)
    json.dump(out, open(os.path.join(args.ksweep, "answer_signal.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
