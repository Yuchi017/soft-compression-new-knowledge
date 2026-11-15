"""Cut FineFineWeb documents into passages of 90-128 tokens (backbone tokenizer), at sentence boundaries,
and split them into train / val / test by document (a document's passages never cross splits).

From each document at most --per_doc passages around the middle are kept (web pages often start with
navigation / boilerplate). Variable length, like the training contexts.

usage: python scripts/build_finefineweb_chunks.py [--train 300 --val 15 --test 30]   (passages per domain)
out  : data/processed/finefineweb_{train,val,test}.jsonl  (id, domain, url, context, n_tokens)
"""
import argparse
import glob
import json
import os
import random
import re

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SENT = re.compile(r"(?<=[.!?])\s+")


def chunks(text, tok, lo, hi):
    """Greedy sentence packing into passages of lo..hi tokens (passages outside the range are dropped)."""
    out, cur = [], ""
    n_tok = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    for s in SENT.split(" ".join(text.split())):
        cand = f"{cur} {s}".strip()
        if n_tok(cand) <= hi:
            cur = cand
            continue
        if cur and lo <= n_tok(cur) <= hi:
            out.append(cur)
        cur = s
    if cur and lo <= n_tok(cur) <= hi:
        out.append(cur)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=300)
    ap.add_argument("--val", type=int, default=15)
    ap.add_argument("--test", type=int, default=30)
    ap.add_argument("--per_doc", type=int, default=2)
    ap.add_argument("--min_tokens", type=int, default=90)
    ap.add_argument("--max_tokens", type=int, default=128)
    ap.add_argument("--tokenizer", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    rng = random.Random(args.seed)
    need = {"test": args.test, "val": args.val, "train": args.train}
    splits = {s: [] for s in need}
    for path in sorted(glob.glob(os.path.join(ROOT, "data", "finefineweb", "*.jsonl"))):
        with open(path) as f:
            docs = [json.loads(l) for l in f]
        rng.shuffle(docs)
        got = {s: 0 for s in need}
        for d in docs:
            split = next((s for s in ("test", "val", "train") if got[s] < need[s]), None)
            if split is None:
                break
            cs = chunks(d["text"], tok, args.min_tokens, args.max_tokens)
            if len(cs) < 3:  # need a real middle
                continue
            mid = len(cs) // 2
            for c in cs[mid:mid + args.per_doc][:need[split] - got[split]]:
                splits[split].append({"id": f"{d['global_id']}#{cs.index(c)}", "domain": d["domain"], "url": d["url"],
                                      "context": c, "n_tokens": len(tok(c, add_special_tokens=False).input_ids)})
                got[split] += 1

    for s, rows in splits.items():
        rng.shuffle(rows)
        path = os.path.join(ROOT, "data", "processed", f"finefineweb_{s}.jsonl")
        with open(path, "w") as f:
            for x in rows:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        lens = sorted(x["n_tokens"] for x in rows)
        print(f"{s:5s} {len(rows):6d} passages, {len({x['domain'] for x in rows})} domains, tokens median "
              f"{lens[len(lens) // 2]} -> {path}")


if __name__ == "__main__":
    main()
