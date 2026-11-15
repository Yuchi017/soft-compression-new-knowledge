"""What does each masked-loss refinement repair? Lost vs. restored content, entity vs. non-entity.

For the first --n passages, the original generator (decoder LoRA off) rewrites the passage from
  start : the checkpoint's own compressor output
  each --mem name=dir : stored vectors (refine_dump / refine_masked format)
and we score the rewrite against the passage: token F1, entity recall (entity_spans, as in the error analysis),
non-entity word recall (clipped bag of words over the words outside entity spans), answer kept. Compared with the
start, an entity / word counts as restored if the start rewrite missed it and the refined rewrite has it, broken if
the reverse.

usage (ragtrain env):
  python scripts/masked_recon_check.py --ckpt <ckpt> --data <test> --mem full=<dir> entity=<dir> ... --out <json>
"""
import argparse
import json
import os
import re
import sys
from collections import Counter

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from refine_dump import load_mem
from train import load_rows
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import contains_entity, entity_spans, token_f1
from src.metrics import match


def words(t):
    return re.sub(r"[^\w]+", " ", t.lower()).split()


def split_passage(text):
    """(entity strings, Counter of non-entity words) of a passage."""
    spans = entity_spans(text)
    ents = sorted({text[a:b] for a, b, _ in spans if words(text[a:b])})
    rest, last = [], 0
    for a, b, _ in spans:
        rest.append(text[last:a])
        last = b
    rest.append(text[last:])
    return ents, Counter(words(" ".join(rest)))


def score(pred, ents, rest):
    have_ent = [contains_entity(pred, e) for e in ents]
    pc = Counter(words(pred))
    have_word = Counter({w: min(c, pc[w]) for w, c in rest.items()})
    return have_ent, have_word


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--answers", default="answers")
    ap.add_argument("--mem", nargs="+", required=True, help="name=dir")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rows = load_rows(args.data, args.n)
    model = CompressRAG.load(args.ckpt).cuda().eval()
    recon, gen = Collator(model, "recon"), Collator(model, "recon", for_generation=True)
    stores = {"start": None, **{kv.split("=", 1)[0]: load_mem(kv.split("=", 1)[1]) for kv in args.mem}}
    preds = {name: [] for name in stores}
    for i in range(0, len(rows), args.batch_size):
        part = rows[i:i + args.batch_size]
        g = {k: v.cuda() for k, v in gen(part).items()}
        for name, store in stores.items():
            with torch.no_grad():
                if store is None:
                    b = {k: v.cuda() for k, v in recon(part).items()}
                    mem = model.compress(b["comp_ids"], b["comp_mask"])
                else:
                    mem = torch.stack([store[r["id"]] for r in part]).cuda()
                with model.model.disable_adapter():
                    preds[name] += model.generate(g["dec_ids"], g["dec_mask"], mem=mem.to(torch.bfloat16), max_new_tokens=220)
        print(f"{len(preds['start'])}/{len(rows)}", flush=True)

    parsed = [split_passage(r["context"]) for r in rows]
    scored = {name: [score(p, e, w) for p, (e, w) in zip(ps, parsed)] for name, ps in preds.items()}
    n_ent = sum(len(e) for e, _ in parsed)
    n_word = sum(sum(w.values()) for _, w in parsed)
    out = {}
    for name in preds:
        s = scored[name]
        res = {"rewrite_f1": sum(token_f1(p, r["context"]) for p, r in zip(preds[name], rows)) / len(rows),
               "answer_kept": sum(float(match(p, r[args.answers])) for p, r in zip(preds[name], rows)) / len(rows),
               "entity_recall": sum(sum(he) for he, _ in s) / n_ent,
               "nonentity_word_recall": sum(sum(hw.values()) for _, hw in s) / n_word}
        if name != "start":
            s0 = scored["start"]
            res["entity_restored"] = sum(b and not a for (h0, _), (h1, _) in zip(s0, s) for a, b in zip(h0, h1)) / n_ent
            res["entity_broken"] = sum(a and not b for (h0, _), (h1, _) in zip(s0, s) for a, b in zip(h0, h1)) / n_ent
            res["word_restored"] = sum(max(0, w1[w] - w0[w]) for (_, w0), (_, w1) in zip(s0, s) for w in w1) / n_word
            res["word_broken"] = sum(max(0, w0[w] - w1[w]) for (_, w0), (_, w1) in zip(s0, s) for w in w0) / n_word
        out[name] = res
        print(name, "  ".join(f"{k} {v:.3f}" for k, v in res.items()), flush=True)
    json.dump({**vars(args), "n_entities": n_ent, "n_nonentity_words": n_word, "per_mem": out},
              open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
