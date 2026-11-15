"""Build the post-cutoff Wikipedia QA set (Fresh) from scripts/fresh_collect.py passages, scripts/gen_webqa.py
--version 3 questions and scripts/judge_webqa.py verdicts.

--stage pool : judged valid and standalone, and not "general" (answerable without the passage); passage cut with the
               shared 128-token window rule (src.windows.shared_truncate), answer must survive the cut.
               -> data/fresh/pool.jsonl {id, title, created, day, question, answers, context}
--stage final: drop questions that Qwen3.5-4B or Llama-3.2-3B answers closed-book (scripts/closed_book.py on the
               pool, names fresh_pool), at most 2 questions per article, random.Random(0) sample of 1,000.
               -> data/processed/fresh_test1000.jsonl, data/processed/pisco_gold_fresh.jsonl (contexts=[context])
"""
import argparse
import json
import os
import random
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains
from src.windows import shared_truncate

F, P = os.path.join(ROOT, "data/fresh"), os.path.join(ROOT, "data/processed")
J = lambda f: [json.loads(l) for l in open(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pool", "final"], required=True)
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    if args.stage == "pool":
        psg = {r["id"]: r for r in J(os.path.join(F, "passages.jsonl"))}
        cand = {r["id"]: r for r in J(os.path.join(F, "candidates.jsonl"))}
        n = defaultdict(int)
        with open(os.path.join(F, "pool.jsonl"), "w") as f:
            for j in J(os.path.join(F, "judged.jsonl")):
                n["judged"] += 1
                if not (j["valid"] and j.get("standalone")):
                    continue
                n["valid"] += 1
                if j["general"]:
                    continue
                n["not_general"] += 1
                c, p = cand[j["id"]], psg[j["id"]]
                ctx = shared_truncate(c["question"], p["context"])
                if not contains(ctx, c["answer"]):
                    continue
                n["kept"] += 1
                f.write(json.dumps({"id": j["id"], "source": "fresh", "title": p["title"], "created": p["created"],
                                    "day": p["day"], "question": c["question"], "answers": [c["answer"]],
                                    "context": ctx}, ensure_ascii=False) + "\n")
        print(dict(n))
        return
    pool = J(os.path.join(F, "pool.jsonl"))
    known = set()
    for d in ("Qwen3.5-4B_Qwen3.5-4B", "Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"):
        for r in J(os.path.join(ROOT, "ckpt", d, "closed_book/qa_eval/fresh_pool.jsonl")):
            if r["match"]:
                known.add(r["id"])
    rng = random.Random(0)
    rows = [r for r in pool if r["id"] not in known]
    rng.shuffle(rows)
    per, out = defaultdict(int), []
    for cap in (2, 3):  # spread over articles first; a third question per article only if short of n
        for r in rows:
            if len(out) < args.n and per[r["title"]] < cap and r not in out:
                per[r["title"]] += 1
                out.append(r)
    print(f"pool {len(pool)}, known closed-book {len(known)}, kept {len(out)} from {len(per)} articles")
    with open(os.path.join(P, "fresh_test1000.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    with open(os.path.join(P, "pisco_gold_fresh.jsonl"), "w") as f:
        f.writelines(json.dumps({**r, "contexts": [r["context"]], "gold_pos": 0}, ensure_ascii=False) + "\n" for r in out)


if __name__ == "__main__":
    main()
