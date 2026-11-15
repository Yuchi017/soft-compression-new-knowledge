"""Overlap of the Part-2 test questions with PISCO's fine-tuning data (naver/pisco finetuning set, 453k rows, each
with its query and 5 retrieved docs), and refinement on the clean subset.

question overlap: normalized question equals a training query (as in App. A.2)
passage overlap : one of the question's top-5 passages shares >= 50% of its 8-word shingles with a single
                  training doc (as in scripts/build_std.py)
Results: PISCO (results/pisco_bergen/<ds>_n1000_k50.jsonl) and xRAG (results/xrag_bergen, top-1 passage only).

usage (ragc env): python scripts/pisco_overlap.py
out: results/pisco_bergen/overlap.json
"""
import glob
import json
import os
import re
import sys
from collections import defaultdict

import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import norm

SETS = ["kilt_nq", "kilt_triviaqa", "kilt_hotpotqa", "asqa", "popqa"]
qkey = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())


def shingles(t, k=8):
    w = norm(t).split()
    return {" ".join(w[i:i + k]) for i in range(max(1, len(w) - k + 1))}


def main():
    res = {}
    for ds in SETS:
        f = os.path.join(ROOT, f"results/pisco_bergen/{ds}_n1000_k50.jsonl")
        if os.path.exists(f):
            res[ds] = {"pisco": {(x := json.loads(l))["id"]: x for l in open(f)}}
        old, new = (os.path.join(ROOT, f"results/xrag_bergen/{ds}_n1000_{s}.jsonl") for s in ("k5", "lr3_k20"))
        if os.path.exists(new):
            ref = {(x := json.loads(l))["id"]: x["xrag_ref_bergen_ok"] for l in open(new)}
            res.setdefault(ds, {})["xrag"] = {(x := json.loads(l))["id"]: {**x, "ref": ref[x["id"]]} for l in open(old)}
    rows = {}
    for ds in res:
        for l in open(os.path.join(ROOT, f"data/processed/bergen_{ds}.jsonl")):
            x = json.loads(l)
            if any(x["id"] in v for v in res[ds].values()):
                rows[x["id"]] = (ds, x)
    # index the test passages
    pas = []  # (id, rank)
    sh, index = [], defaultdict(list)
    for i, (ds, x) in rows.items():
        for rank, c in enumerate(x["contexts"]):
            s = shingles(c)
            for h in s:
                index[h].append(len(pas))
            pas.append((i, rank)); sh.append(len(s))
    best = [0.0] * len(pas)
    train_q = set()
    for f in sorted(glob.glob(os.path.join(ROOT, "data/pisco_finetuning_data/data/*.parquet"))):
        t = pq.read_table(f, columns=["query", "docs"])
        for q, docs in zip(t.column("query").to_pylist(), t.column("docs").to_pylist()):
            train_q.add(qkey(q))
            for d in docs:
                hits = defaultdict(int)
                for h in shingles(d):
                    for j in index.get(h, ()):
                        hits[j] += 1
                for j, c in hits.items():
                    if c / sh[j] > best[j]:
                        best[j] = c / sh[j]
        print(f, flush=True)
    p_over = defaultdict(lambda: [False] * 5)
    for (i, rank), b in zip(pas, best):
        p_over[i][rank] = b >= 0.5
    out = {}
    for ds, models in res.items():
        out[ds] = {}
        for model, r in models.items():
            k = 5 if model == "pisco" else 1
            q = {i for i in r if qkey(rows[i][1]["question"]) in train_q}
            p = {i for i in r if any(p_over[i][:k])}
            clean = [i for i in r if i not in q and i not in p]
            o, f = ("pisco_bergen_ok", "pisco_ref_bergen_ok") if model == "pisco" else ("xrag_bergen_ok", "ref")
            m = lambda ids, key: sum(r[i][key] for i in ids) / len(ids) if ids else None
            out[ds][model] = {"n": len(r), "question_overlap": len(q), "passage_overlap": len(p), "clean": len(clean),
                              "all": [m(list(r), o), m(list(r), f)], "clean_scores": [m(clean, o), m(clean, f)],
                              "clean_raw": m(clean, "upper_bergen_ok"), "clean_closed": m(clean, "closed_bergen_ok"),
                              "all_raw": m(list(r), "upper_bergen_ok"),
                              "clean_up": sum(r[i][f] > r[i][o] for i in clean),
                              "clean_down": sum(r[i][f] < r[i][o] for i in clean)}
            print(ds, model, out[ds][model], flush=True)
    json.dump({ds: sorted(i for i in rows if rows[i][0] == ds and not any(p_over[i]) and qkey(rows[i][1]["question"]) not in train_q)
               for ds in res}, open(os.path.join(ROOT, "results/pisco_bergen/overlap_clean_ids.json"), "w"))
    json.dump(out, open(os.path.join(ROOT, "results/pisco_bergen/overlap.json"), "w"), indent=2)


if __name__ == "__main__":
    main()
