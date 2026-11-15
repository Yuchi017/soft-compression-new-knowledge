"""Synthetic questions for QA-targeted refinement (2026-11-11). Index time: only the passage is known.

1. The original generator (Qwen3.5-4B, adapters off) reads the raw passage and writes --n_q short factual questions.
2. The same generator answers each question from the raw passage, in the QA format of training (src.compress.data
   SYSTEM prompt, "Background: ... Question: ..."): the uncompressed teacher, as for the distillation targets.
out: results/qgen/<set>.jsonl  {"id", "qa": [{"q", "a"}]}

usage: CUDA_VISIBLE_DEVICES=1 python scripts/qgen.py --set swap2_sub
"""
import argparse
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from grad_align import CK, DATA
from src.compress.data import SYSTEM, TEMPLATE_KW
from src.compress.model import CompressRAG

ASK = ("Passage:\n{ctx}\n\nWrite {n} different questions about this passage. Each question must be answerable with a "
       "short phrase copied from the passage (a name, number, date, place or term), and the questions must ask about "
       "different facts. Output only the questions, one per line, without numbering or answers.")


@torch.no_grad()
def generate(model, prompts, max_new):
    tok = model.tok
    tok.padding_side = "left"
    ids = [tok.apply_chat_template(p, add_generation_prompt=True, **TEMPLATE_KW) for p in prompts]
    n = max(map(len, ids))
    inp = torch.tensor([[tok.pad_token_id] * (n - len(x)) + x for x in ids]).cuda()
    att = (torch.arange(n)[None, :] >= torch.tensor([n - len(x) for x in ids])[:, None]).long().cuda()
    with model.model.disable_adapter():
        out = model.model.generate(input_ids=inp, attention_mask=att, max_new_tokens=max_new, do_sample=False,
                                   pad_token_id=tok.pad_token_id)
    return [tok.decode(o[n:], skip_special_tokens=True).strip() for o in out]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(DATA))
    ap.add_argument("--n", type=int, default=1000)
    ap.add_argument("--n_q", type=int, default=4)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--out", default="results/qgen")
    ap.add_argument("--show", type=int, default=0, help="print the first N passages and stop")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, f"{args.set}.jsonl")
    if os.path.exists(path) and not args.show:
        print("exists", path)
        return
    items = [json.loads(l) for l in open(DATA[args.set])][:args.show or args.n]
    model = CompressRAG.load(CK).cuda().eval()
    qs = []
    for i in range(0, len(items), args.bs):
        part = items[i:i + args.bs]
        outs = generate(model, [[{"role": "user", "content": ASK.format(ctx=x["context"], n=args.n_q)}] for x in part], 160)
        for o in outs:
            lines = [l.strip().lstrip("-*0123456789.) ").strip() for l in o.splitlines()]
            qs.append([l for l in lines if l.endswith("?")][:args.n_q])
    flat = [(k, q) for k, ql in enumerate(qs) for q in ql]
    ans = []
    for i in range(0, len(flat), args.bs * 2):
        part = flat[i:i + args.bs * 2]
        ans += generate(model, [[{"role": "system", "content": SYSTEM},
                                 {"role": "user", "content": f"Background:\n{items[k]['context']}\n\nQuestion: {q}"}]
                                for k, q in part], 32)
    res = [{"id": x["id"], "qa": []} for x in items]
    bad = ("not state", "not mention", "does not", "doesn't", "not provided", "not specified", "no information")
    for (k, q), a in zip(flat, ans):
        a = a.replace("**", "").strip().rstrip(".")
        if a and len(a.split()) <= 12 and not any(b in a.lower() for b in bad):
            res[k]["qa"].append({"q": q, "a": a})
    if args.show:
        for x, r in zip(items, res):
            print("PASSAGE:", x["context"][:300], "...\nQUESTION (test):", x["question"])
            for qa in r["qa"]:
                print("  Q:", qa["q"], "\n  A:", qa["a"])
            print()
        return
    with open(path, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in res)
    print("wrote", path, "questions per passage:", sum(len(r["qa"]) for r in res) / len(res))


if __name__ == "__main__":
    main()
