"""Swap-Sub with 5 passages per question (2026-11-12), built as Fresh / Web QA top 5 (scripts/build_webqa5.py): the
substituted gold passage + 4 BM25 distractors.

Pool: the Wikipedia test passages (pisco_qca_test.jsonl) and the other Swap-Sub test passages. Distractors are the
top BM25 hits for the question, excluding the gold passage, its original (unsubstituted) version, and any passage that
contains the substitute or an original answer, so the gold passage is the only one with the answer it asks for and no
passage restates the replaced fact. Gold position (0-4) drawn uniformly with a fixed seed.
usage: python3 scripts/build_swap5.py
out  : data/processed/swap5_test.jsonl  (rows of qca_swap_v2_test1000 + contexts [5], gold_pos, gold_bm25_rank)
"""
import ast
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_webqa5 import BM25, norm

D = os.path.join(ROOT, "data/processed")
as_list = lambda x: ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else (x if isinstance(x, list) else [x])

rows = [json.loads(l) for l in open(os.path.join(D, "qca_swap_v2_test1000.jsonl"))]
wiki = list(dict.fromkeys(json.loads(l)["context"] for l in open(os.path.join(D, "pisco_qca_test.jsonl"))))
pool = wiki + [r["context"] for r in rows]
index = BM25(pool)
rng = random.Random(0)
out, ranks = [], []
for k, r in enumerate(rows):
    g = len(wiki) + k
    answers = [norm(a) for a in as_list(r["sub_answers"]) + as_list(r["org_answers"]) if a]
    org = norm(r["org_context"])
    hits = index.search(r["question"])
    ranks.append(hits.index(g) + 1 if g in hits else None)
    ok = lambda i: i != g and norm(pool[i]) != org and not any(a in norm(pool[i]) for a in answers)
    dis = [pool[i] for i in hits if ok(i)][:4]
    if len(dis) < 4:
        continue
    pos = rng.randrange(5)
    ctx = dis[:pos] + [r["context"]] + dis[pos:]
    out.append({**r, "contexts": ctx, "gold_pos": pos, "gold_bm25_rank": ranks[-1]})
with open(os.path.join(D, "swap5_test.jsonl"), "w") as f:
    f.writelines(json.dumps(o, ensure_ascii=False) + "\n" for o in out)
rk = [x for x in ranks if x]
print(f"{len(out)} questions; pool {len(pool)}; gold BM25 top1 {sum(x == 1 for x in rk) / len(ranks):.2f}, "
      f"top5 {sum(x <= 5 for x in rk) / len(ranks):.2f}")
