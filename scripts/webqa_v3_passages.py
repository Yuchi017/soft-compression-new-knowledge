"""Passages for Web QA v3 experiments. Documents: raw FineFineWeb pages (data/finefineweb/*.jsonl) never used in any
existing split (finefineweb_{train,val,test}), sampled evenly over the 67 domains. For each document three passage
variants of 90-128 Qwen tokens, cut at sentence boundaries (same packing as scripts/build_finefineweb_chunks.py):
  mid      : the middle chunk of the page (Web QA v2 recipe)
  first    : the first chunk of the page (where pages usually name their subject)
  titlemid : "<page title>. <middle chunk>" when the first line looks like a title (2-20 words, no final period),
             the middle chunk shortened at a sentence boundary so the whole passage stays <= 128 tokens; else none

usage (ragtrain env): python scripts/webqa_v3_passages.py --per_domain 2 --seed 1 --out data/webqa_v3/pilot_passages.jsonl
out  : jsonl {doc_id, domain, url, variant, id, context, n_tokens, title}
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


def chunks(text, n_tok, lo, hi):
    out, cur = [], ""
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


def title_of(text):
    first = text.split("\n", 1)[0].strip()
    return first if 2 <= len(first.split()) <= 20 and not first.endswith((".", "!", "?", ":")) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per_domain", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--exclude", nargs="*", default=[], help="extra jsonl files whose doc ids must not be used")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")
    n_tok = lambda t: len(tok(t, add_special_tokens=False).input_ids)
    used = set()
    for f in glob.glob(os.path.join(ROOT, "data/processed/finefineweb_*.jsonl")) + args.exclude:
        for l in open(f):
            used.add(json.loads(l)["id"].split("#")[0].replace("webtrain:", "").replace("v3:", ""))
    rng = random.Random(args.seed)
    out = []
    for path in sorted(glob.glob(os.path.join(ROOT, "data/finefineweb/*.jsonl"))):
        docs = [json.loads(l) for l in open(path)]
        rng.shuffle(docs)
        got = 0
        for d in docs:
            if got >= args.per_domain:
                break
            if d["global_id"] in used:
                continue
            cs = chunks(d["text"], n_tok, 90, 128)
            if len(cs) < 3:
                continue
            title, mid = title_of(d["text"]), len(cs) // 2
            rows = {"mid": cs[mid], "first": cs[0]}
            if title:
                body = ""
                for s in SENT.split(cs[mid]):
                    if n_tok(f"{title}. {body} {s}".strip()) > 128:
                        break
                    body = f"{body} {s}".strip()
                if n_tok(body) >= 60:
                    rows["titlemid"] = f"{title}. {body}"
            for v, c in rows.items():
                out.append({"doc_id": d["global_id"], "domain": d["domain"], "url": d["url"], "variant": v,
                            "id": f"v3:{d['global_id']}#{v}", "context": c, "n_tokens": n_tok(c), "title": title})
            got += 1
    with open(args.out, "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    from collections import Counter
    print(len({r['doc_id'] for r in out}), "docs;", dict(Counter(r["variant"] for r in out)), "->", args.out)


if __name__ == "__main__":
    main()
