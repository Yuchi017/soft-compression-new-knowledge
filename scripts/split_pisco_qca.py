"""Split data/processed/pisco_qca.jsonl into train / val / test, stratified by source.

No leakage between splits: items that share a question (normalized text) OR a source document (same first
12 normalized words of the context; contexts cut from the same retrieved doc share their start) are joined
into one group (union-find), and a whole group goes to a single split. Afterwards, val/test items whose
context still shares >= 50% of its 8-word shingles with a train context are moved to train.
Check with scripts/check_split_overlap.py.
NOTE: released PISCO/OSCAR were trained on ALL of these questions -> val/test here are only valid for models
we train ourselves on the train split (from scratch), not for evaluating the released checkpoints.

With --answerable (default on), only items the LLM judge marked answerable from the context are kept
(data/processed/answerability/pisco_qca.jsonl, produced by scripts/answerability.py --data pisco_qca).

usage: python scripts/split_pisco_qca.py [--n_val 2000] [--n_test 5000] [--no_answerable]
out  : data/processed/pisco_qca_{train,val,test}.jsonl
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import norm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no_answerable", action="store_true", help="do not apply the answerability filter")
    args = ap.parse_args()

    proc = os.path.join(ROOT, "data", "processed")
    with open(os.path.join(proc, "pisco_qca.jsonl")) as f:
        rows = [json.loads(l) for l in f]
    if not args.no_answerable:
        with open(os.path.join(proc, "answerability", "pisco_qca.jsonl")) as f:
            ok = {r["id"] for r in map(json.loads, f) if r["answerable"]}
        n0 = len(rows)
        rows = [x for x in rows if x["id"] in ok]
        print(f"answerability filter: kept {len(rows)}/{n0} ({100 * len(rows) / n0:.1f}%)")

    # union-find over items sharing a question or a source document
    qkey = lambda q: "q:" + re.sub(r"[^a-z0-9]", "", q.lower())
    dkey = lambda c: "d:" + " ".join(norm(c).split()[:12])
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for x in rows:
        a, b = find(qkey(x["question"])), find(dkey(x["context"]))
        if a != b:
            parent[a] = b
    groups = defaultdict(list)
    for x in rows:
        groups[find(qkey(x["question"]))].append(x)
    by_source = defaultdict(list)
    for g in groups.values():
        by_source[Counter(x["source"] for x in g).most_common(1)[0][0]].append(g)
    sizes = sorted((len(g) for g in groups.values()), reverse=True)
    print(f"groups: {len(groups)}  largest: {sizes[:5]}  singletons: {sum(s == 1 for s in sizes)}")

    random.seed(args.seed)
    n_items = len(rows)
    splits = {"train": [], "val": [], "test": []}
    for src, gs in sorted(by_source.items()):
        random.shuffle(gs)
        src_items = sum(len(g) for g in gs)
        targets = {"val": round(args.n_val * src_items / n_items), "test": round(args.n_test * src_items / n_items)}
        got = {"val": 0, "test": 0}
        for g in gs:  # fill val, then test, by ITEM count; everything else -> train
            dest = next((d for d in ("val", "test") if got[d] < targets[d]), "train")
            if dest != "train":
                got[dest] += len(g)
            splits[dest] += g

    # content-level check: val/test items whose context shares >= 50% of its 8-word shingles with a single
    # train context (e.g. overlapping windows of the same article) are moved to train
    def shingles(t, k=8):
        w = norm(t).split()
        return {hash(" ".join(w[i:i + k])) for i in range(max(0, len(w) - k + 1))}

    for dest in ("val", "test"):
        sh = [shingles(x["context"]) for x in splits[dest]]
        index = defaultdict(list)
        for k, s_ in enumerate(sh):
            for h in s_:
                index[h].append(k)
        bad = set()
        for x in splits["train"]:
            hits = Counter(k for h in shingles(x["context"]) for k in index.get(h, ()))
            bad |= {k for k, c in hits.items() if c / max(1, len(sh[k])) >= 0.5}
        splits["train"] += [x for k, x in enumerate(splits[dest]) if k in bad]
        splits[dest] = [x for k, x in enumerate(splits[dest]) if k not in bad]
        print(f"{dest}: moved {len(bad)} items to train (context overlaps a train context)")

    for name, xs in splits.items():
        random.shuffle(xs)
        with open(os.path.join(proc, f"pisco_qca_{name}.jsonl"), "w") as f:
            for x in xs:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        print(f"{name:5s} {len(xs):6d}  {dict(Counter(x['source'] for x in xs).most_common())}")
    print(f"multi-item groups (shared question or document): {sum(len(g) > 1 for g in groups.values())}")


if __name__ == "__main__":
    main()
