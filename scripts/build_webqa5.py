"""Web QA with 5 passages per question (PISCO's top-5 setting): the gold passage + 4 BM25 distractors.

Pool: all FineFineWeb chunks (train / val / test, ~25k, the same 128-token chunks). Distractors are the top BM25
hits for the question, excluding the gold passage, any chunk of the same web page (same url) and any chunk that
contains the answer string, so the gold passage is the only one with the answer. The gold position (0-4) is drawn
uniformly with a fixed seed. Only judged-valid questions (scripts/judge_webqa.py) are kept, and, where the judge
rated it (question set v2), only standalone ones.

usage: python3 scripts/build_webqa5.py
out  : data/processed/webqa5v2_test.jsonl {id, domain, question, answers, context (gold), contexts [5], gold_pos,
       gold_bm25_rank, type, general}
"""
import argparse
import json
import math
import os
import random
import re
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/processed")
STOP = set("a an the of in on at to for and or is are was were be been by with from as that this which what who whom "
           "whose when where why how does did do it its into than then there their they he she his her".split())


def toks(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in STOP]


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


class BM25:
    def __init__(self, docs, k1=0.9, b=0.4):
        self.k1, self.b = k1, b
        self.tf = [Counter(toks(d)) for d in docs]
        self.len = [sum(c.values()) for c in self.tf]
        self.avg = sum(self.len) / len(self.len)
        df = Counter(w for c in self.tf for w in c)
        n = len(docs)
        self.idf = {w: math.log(1 + (n - f + 0.5) / (f + 0.5)) for w, f in df.items()}
        self.post = defaultdict(list)
        for i, c in enumerate(self.tf):
            for w in c:
                self.post[w].append(i)

    def search(self, query):
        score = defaultdict(float)
        for w in set(toks(query)):
            for i in self.post.get(w, []):
                f = self.tf[i][w]
                score[i] += self.idf[w] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * self.len[i] / self.avg))
        return sorted(score, key=score.get, reverse=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cand", default=os.path.join(D, "webqa2_candidates.jsonl"))
    ap.add_argument("--judged", default=os.path.join(D, "webqa2_judged.jsonl"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(D, "webqa5v2_test.jsonl"))
    args = ap.parse_args()
    pool = [json.loads(l) for s in ("train", "val", "test") for l in open(os.path.join(D, f"finefineweb_{s}.jsonl"))]
    index = BM25([p["context"] for p in pool])
    pos_of = {p["id"]: i for i, p in enumerate(pool)}
    judged = {j["id"]: j for j in map(json.loads, open(args.judged))}
    rng = random.Random(args.seed)
    out, ranks = [], []
    for r in map(json.loads, open(args.cand)):
        j = judged.get(r["id"])
        if not j or j["valid"] is not True or j.get("standalone") is False:
            continue
        hits = index.search(r["question"])
        g = pos_of[r["id"]]
        ranks.append(hits.index(g) + 1 if g in hits else None)
        a = norm(r["answer"])
        ok = lambda i: i != g and pool[i]["url"] != pool[g]["url"] and a not in norm(pool[i]["context"])
        dis = [i for i in hits if ok(i)][:4]
        while len(dis) < 4:  # too few BM25 hits (very short question): fill with random passages
            i = rng.randrange(len(pool))
            if ok(i) and i not in dis:
                dis.append(i)
        k = rng.randrange(5)
        ctx = [pool[i]["context"] for i in dis]
        ctx.insert(k, r["context"])
        out.append({"id": r["id"], "domain": r["domain"], "question": r["question"], "answers": [r["answer"]],
                    "context": r["context"], "contexts": ctx, "distractor_ids": [pool[i]["id"] for i in dis],
                    "gold_pos": k, "gold_bm25_rank": ranks[-1], "type": r["type"], "general": j["general"]})
    with open(args.out, "w") as f:
        for o in out:
            f.write(json.dumps(o, ensure_ascii=False) + "\n")
    rk = [x for x in ranks if x]
    print(f"{len(out)} questions -> {args.out}; gold BM25 rank: top1 {sum(x == 1 for x in rk) / len(ranks):.2f}, "
          f"top5 {sum(x <= 5 for x in rk) / len(ranks):.2f}, general {sum(o['general'] is True for o in out) / len(out):.2f}")


if __name__ == "__main__":
    main()
