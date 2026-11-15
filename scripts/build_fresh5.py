"""Fresh with 5 passages per question (PISCO's top-5 setting), built as Web QA's (scripts/build_webqa5.py):
the gold passage + 4 BM25 distractors.

Pool: all 2,002 Fresh passages (data/fresh/passages.jsonl, 2026 Wikipedia articles). Distractors are the top BM25
hits for the question, excluding any passage of the same article and any passage that contains the answer string,
so the gold passage is the only one with the answer. The gold position (0-4) is drawn uniformly with a fixed seed.
xRAG's top 1 is the gold passage, i.e. the gold-passage run (results/xrag_gold/fresh_lr3_k20).

usage (ragtrain env): python scripts/build_fresh5.py
out  : data/processed/fresh5_test.jsonl {id, title, question, answers, context (gold), contexts [5], gold_pos,
       gold_bm25_rank, distractor_ids}
"""
import argparse
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_webqa5 import BM25, norm

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.windows import shared_truncate

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/processed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(D, "fresh_test1000.jsonl"))
    ap.add_argument("--pool", default=os.path.join(ROOT, "data/fresh/passages.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(D, "fresh5_test.jsonl"))
    args = ap.parse_args()
    pool = [json.loads(l) for l in open(args.pool)]
    index = BM25([p["context"] for p in pool])
    art = lambda pid: pid.split(":")[1]  # fresh:{pageid}:{k}
    rng = random.Random(args.seed)
    out, ranks = [], []
    for r in map(json.loads, open(args.data)):
        hits = index.search(r["question"])
        same = [i for i, p in enumerate(pool) if p["id"] == r["id"]]
        ranks.append(hits.index(same[0]) + 1 if same and same[0] in hits else None)
        a = norm(r["answers"][0])
        ok = lambda i: art(pool[i]["id"]) != art(r["id"]) and a not in norm(pool[i]["context"])
        dis = [i for i in hits if ok(i)][:4]
        while len(dis) < 4:  # too few BM25 hits: fill with random passages
            i = rng.randrange(len(pool))
            if ok(i) and i not in dis:
                dis.append(i)
        k = rng.randrange(5)
        ctx = [shared_truncate(r["question"], pool[i]["context"]) for i in dis]  # same 128-token window rule
        ctx.insert(k, r["context"])  # the gold passage as truncated in the test set
        out.append({"id": r["id"], "title": r["title"], "question": r["question"], "answers": r["answers"],
                    "context": r["context"], "contexts": ctx, "distractor_ids": [pool[i]["id"] for i in dis],
                    "gold_pos": k, "gold_bm25_rank": ranks[-1]})
    with open(args.out, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    rk = [x for x in ranks if x]
    print(f"{len(out)} questions -> {args.out}; gold BM25 rank: top1 {sum(x == 1 for x in rk) / len(ranks):.2f}, "
          f"top5 {sum(x <= 5 for x in rk) / len(ranks):.2f}")


if __name__ == "__main__":
    main()
