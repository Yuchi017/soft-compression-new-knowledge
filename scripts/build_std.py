"""Part-1 standard benchmarks (gold passage, our models): NQ (KILT dev), PopQA (test), NQ-Swap, 1,000 questions each,
built like our own test split and decontaminated against our training split.

NQ / PopQA: as in scripts/build_pisco_qca.py, the passage is the highest-ranked of the question's top-5 retrieved
passages (data/processed/bergen_<ds>.jsonl, SPLADE-v3 + DeBERTa over KILT-100w) that contains a gold answer, cut with
the shared window rule (src.windows.shared_truncate); the answer must survive the cut. No LLM answerability judge.
NQ-Swap: data/processed/nq_swap.jsonl (scripts/build_nq_swap.py: paragraphs only, answers survive the cut); the
question is asked on the substituted passage (context = sub_context; org_answers -> leak).
Decontamination (as in scripts/split_pisco_qca.py): drop items whose normalized question occurs in our training
split, or whose passage (the original passage for NQ-Swap) shares >= 50% of its 8-word shingles with a single
training passage. Then random.Random(0).sample(..., 1000).

usage: python scripts/build_std.py
out: data/processed/std_{nq,popqa,nqswap}_test1000.jsonl, data/processed/std_decontam.json (counts)
"""
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains, norm
from src.windows import shared_truncate

P = os.path.join(ROOT, "data/processed")
J = lambda f: [json.loads(l) for l in open(os.path.join(P, f))]
qkey = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def shingles(t, k=8):
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def gold_passage(r):
    for c in r["contexts"]:
        if any(contains(c, a) for a in r["answers"]):
            cut = shared_truncate(r["question"], c)
            if any(contains(cut, a) for a in r["answers"]):
                return cut
            return None  # as in our pool: the highest-ranked answer-bearing passage must keep the answer
    return None


def main():
    train = J("pisco_qca_train.jsonl")
    train_q = {qkey(x["question"]) for x in train}
    sets = {}
    for name, f in (("nq", "bergen_kilt_nq.jsonl"), ("popqa", "bergen_popqa.jsonl")):
        rows = []
        for r in J(f):
            c = gold_passage(r)
            if c:
                rows.append({"id": r["id"], "source": name, "question": r["question"], "answers": r["answers"], "context": c})
        sets[name] = rows
    sets["nqswap"] = [{"id": f"nqswap{x['id']}", "source": "nqswap", "question": x["question"], "context": x["sub_context"],
                       "sub_context": x["sub_context"], "org_context": x["org_context"], "sub_answers": x["sub_answers"],
                       "org_answers": x["org_answers"]} for x in J("nq_swap.jsonl")]

    # passage overlap: index the candidate passages, stream the training passages once
    cand = [(name, k, x.get("org_context", x["context"])) for name, rows in sets.items() for k, x in enumerate(rows)]
    sh = [shingles(c) for _, _, c in cand]
    index = defaultdict(list)
    for i, s in enumerate(sh):
        for h in s:
            index[h].append(i)
    best = [0.0] * len(cand)
    for x in train:
        hits = Counter(i for h in shingles(x["context"]) for i in index.get(h, ()))
        for i, c in hits.items():
            best[i] = max(best[i], c / max(1, len(sh[i])))
    bad_passage = {(cand[i][0], cand[i][1]) for i, v in enumerate(best) if v >= 0.5}

    stats = {}
    for name, rows in sets.items():
        bad_q = {k for k, x in enumerate(rows) if qkey(x["question"]) in train_q}
        bad_p = {k for (n, k) in bad_passage if n == name}
        clean = [x for k, x in enumerate(rows) if k not in bad_q and k not in bad_p]
        sample = random.Random(0).sample(clean, min(1000, len(clean)))
        with open(os.path.join(P, f"std_{name}_test1000.jsonl"), "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in sample)
        stats[name] = {"candidates": len(rows), "question_seen": len(bad_q), "passage_overlap": len(bad_p),
                       "removed": len(bad_q | bad_p), "clean": len(clean), "sampled": len(sample)}
        print(name, stats[name], flush=True)
    json.dump(stats, open(os.path.join(P, "std_decontam.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
