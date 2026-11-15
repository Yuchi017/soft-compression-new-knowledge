"""Familiar data with five retrieved passages for our models (2026-11-12): the same 1,000 NQ (KILT dev) and HotpotQA
(KILT dev) questions PISCO was evaluated on (results/pisco_bergen/kilt_<ds>_n1000_k50.jsonl), each with its top-5
passages of BERGEN's retrieval (SPLADE-v3 + DeBERTa-v3 over KILT Wikipedia; data/processed/bergen_kilt_<ds>.jsonl),
in rank order, each cut to its first 128 tokens (Qwen3.5-4B tokenizer), as every passage of our other sets fits the
compressors' 128-token window; `context` = the top-ranked passage (only used by scripts that need one). Every row is marked `clean` as in scripts/build_std.py against our training split
(data/processed/pisco_qca_train.jsonl): its normalized question does not occur there and none of its five passages
shares >= 50% of its 8-word shingles with a single training passage. Results are reported on all 1,000 (same
questions as PISCO) and on the clean subset.
usage: python3 scripts/build_bergen5.py
out: data/processed/bergen5_{nq,hotpotqa}.jsonl {id, question, answers, contexts[5], clean}, passages_bergen5_*.jsonl
     (via qa_eval_multi --dump_passages), data/processed/bergen5_decontam.json
"""
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from build_std import J, P, qkey, shingles
from transformers import AutoTokenizer

TOK = AutoTokenizer.from_pretrained("Qwen/Qwen3.5-4B")


def cut(t, n=128):
    ids = TOK(t, add_special_tokens=False).input_ids
    return t if len(ids) <= n else TOK.decode(ids[:n]).strip()


def main():
    train = J("pisco_qca_train.jsonl")
    train_q = {qkey(x["question"]) for x in train}
    sets = {}
    for ds in ("nq", "hotpotqa"):
        pool = {r["id"]: r for r in J(f"bergen_kilt_{ds}.jsonl")}
        ids = [json.loads(l)["id"] for l in open(os.path.join(ROOT, f"results/pisco_bergen/kilt_{ds}_n1000_k50.jsonl"))]
        sets[ds] = [{"id": i, "question": pool[i]["question"], "answers": pool[i]["answers"],
                     "contexts": [cut(c) for c in pool[i]["contexts"][:5]]} for i in ids]
        for x in sets[ds]:
            x["context"] = x["contexts"][0]
    cand = [(ds, k, j, c) for ds, rows in sets.items() for k, x in enumerate(rows) for j, c in enumerate(x["contexts"])]
    sh = [shingles(c) for *_, c in cand]
    index = defaultdict(list)
    for i, s in enumerate(sh):
        for h in s:
            index[h].append(i)
    best = [0.0] * len(cand)
    for x in train:
        hits = Counter(i for h in shingles(x["context"]) for i in index.get(h, ()))
        for i, c in hits.items():
            best[i] = max(best[i], c / max(1, len(sh[i])))
    bad = {(cand[i][0], cand[i][1]) for i, v in enumerate(best) if v >= 0.5}
    stats = {}
    for ds, rows in sets.items():
        for k, x in enumerate(rows):
            q_seen = qkey(x["question"]) in train_q
            x["clean"] = not q_seen and (ds, k) not in bad
        with open(os.path.join(P, f"bergen5_{ds}.jsonl"), "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in rows)
        stats[ds] = {"n": len(rows), "question_seen": sum(qkey(x["question"]) in train_q for x in rows),
                     "passage_overlap": sum((ds, k) in bad for k in range(len(rows))), "clean": sum(x["clean"] for x in rows)}
        print(ds, stats[ds], flush=True)
    json.dump(stats, open(os.path.join(P, "bergen5_decontam.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
