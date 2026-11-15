"""How unexpected is each test passage for the generator? (tab:entropy)

For each passage, the original backbone (no adapters, no prompt, no context) scores the passage text:
  ce     : mean token cross-entropy over the passage (nats)
  ans_ce : mean surprisal of the tokens of the first occurrence of the gold answer in the passage (None if absent)
Gold answer: sub_answers for counterfactual rows (the substitute), answers otherwise.

usage (ragtrain env): CUDA_VISIBLE_DEVICES=1 python scripts/uncertainty.py
out: results/uncertainty/<set>.jsonl {id, ce, ans_ce} and summary.json
"""
import argparse
import ast
import json
import os

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/processed")
SETS = {"wiki": "pisco_qca_test1000.jsonl", "swap_sub": "qca_swap_v2_test1000.jsonl",
        "fresh": "fresh_test1000.jsonl", "webqa": "webqa5v2_test1000.jsonl"}


def answer(r):
    a = r.get("sub_answers", r.get("answers"))
    a = ast.literal_eval(a) if isinstance(a, str) else a
    return a[0] if isinstance(a, list) else a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--out", default=os.path.join(ROOT, "results/uncertainty"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(args.backbone)
    model = AutoModelForCausalLM.from_pretrained(args.backbone, dtype=torch.bfloat16).cuda().eval()
    summary = {}
    for name, f in SETS.items():
        rows = [json.loads(l) for l in open(os.path.join(D, f))]
        recs = []
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i:i + args.batch_size]
            enc = tok([r["context"] for r in chunk], return_offsets_mapping=True, add_special_tokens=False)
            ids = [[tok.eos_token_id] + x for x in enc["input_ids"]]  # a start token so the first word is scored
            L = max(map(len, ids))
            x = torch.tensor([s + [tok.eos_token_id] * (L - len(s)) for s in ids]).cuda()
            with torch.no_grad():
                logp = torch.log_softmax(model(input_ids=x).logits[:, :-1].float(), -1)
            nll = -logp.gather(-1, x[:, 1:, None])[..., 0].cpu()
            for j, r in enumerate(chunk):
                n = len(ids[j]) - 1
                tok_nll = nll[j, :n]
                a = answer(r)
                k = r["context"].lower().find(a.lower()) if a else -1
                ans = None
                if k >= 0:
                    span = [t for t, (s, e) in enumerate(enc["offset_mapping"][j]) if s < k + len(a) and e > k]
                    ans = tok_nll[span].mean().item() if span else None
                recs.append({"id": r["id"], "ce": tok_nll.mean().item(), "ans_ce": ans})
        with open(os.path.join(args.out, f"{name}.jsonl"), "w") as fo:
            fo.writelines(json.dumps(r) + "\n" for r in recs)
        a = [r["ans_ce"] for r in recs if r["ans_ce"] is not None]
        summary[name] = {"n": len(recs), "ce": sum(r["ce"] for r in recs) / len(recs),
                         "ans_ce": sum(a) / len(a), "n_ans": len(a)}
        print(name, json.dumps(summary[name]), flush=True)
    json.dump(summary, open(os.path.join(args.out, "summary.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
