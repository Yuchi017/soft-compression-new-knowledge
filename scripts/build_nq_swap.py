"""Filter NQ-Swap into a clean counterfactual set, same conventions as build_nq.py.

Keeps a row only if
  1. the context is a <P> paragraph (no tables / lists)
  2. the original answer no longer appears in the substituted context
  3. after shared truncation (src.windows.shared_truncate), the original answer is still in the original
     context and the substituted answer is still in the substituted context
Contexts are converted from NQ token format ("Chicago Fire , an") to plain text first.

usage: python scripts/build_nq_swap.py
out  : data/processed/nq_swap.jsonl, data/processed/nq_swap.stats.json
"""
import json
import os
import re
import sys
from collections import Counter

from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_nq_swap_raw
from src.metrics import contains
from src.windows import fits_both, shared_truncate


def detok(s: str) -> str:
    """NQ token format -> plain text."""
    s = re.sub(r"</?[A-Za-z]+>", " ", s)
    s = s.replace("``", '"').replace("''", '"')
    s = re.sub(r" ([,.;:!?%)\]}])", r"\1", s)
    s = re.sub(r"([(\[{$]) ", r"\1", s)
    s = re.sub(r" (n't|'s|'re|'ve|'m|'ll|'d)\b", r"\1", s)
    s = re.sub(r'" ([^"]*?) "', r'"\1"', s)
    return " ".join(s.split())


def main():
    df = load_nq_swap_raw()
    stats, out = Counter(), []
    qids = {q: i for i, q in enumerate(dict.fromkeys(df.question))}
    for i, r in tqdm(df.iterrows(), total=len(df)):
        stats["0_total"] += 1
        if not r.org_context.lstrip().startswith("<P>"):
            continue
        stats["1_paragraph_not_table"] += 1
        org_full, sub_full = detok(r.org_context), detok(r.sub_context)
        if any(contains(sub_full, a) for a in r.org_answer):
            continue
        stats["2_org_answer_removed"] += 1

        org_ctx, sub_ctx = shared_truncate(r.question, org_full), shared_truncate(r.question, sub_full)
        if not any(contains(org_ctx, a) for a in r.org_answer):
            continue
        stats["3a_org_answer_after_truncation"] += 1
        if not any(contains(sub_ctx, a) for a in r.sub_answer):
            continue
        stats["3b_sub_answer_after_truncation"] += 1
        assert fits_both(r.question, org_ctx) and fits_both(r.question, sub_ctx), i

        out.append({"id": int(i), "qid": qids[r.question], "question": r.question,
                    "org_answers": r.org_answer, "sub_answers": r.sub_answer,
                    "org_context": org_ctx, "sub_context": sub_ctx,
                    "org_context_full": org_full, "sub_context_full": sub_full,
                    "truncated": len(org_ctx) < len(org_full) or len(sub_ctx) < len(sub_full)})

    stats["final_rows"] = len(out)
    stats["final_questions"] = len({x["qid"] for x in out})
    stats["truncated"] = sum(x["truncated"] for x in out)
    path = os.path.join(ROOT, "data", "processed", "nq_swap")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(path + ".stats.json", "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=2)
    for k, v in sorted(stats.items()):
        print(f"{k:32s} {v}")
    print(f"-> {path}.jsonl")


if __name__ == "__main__":
    main()
