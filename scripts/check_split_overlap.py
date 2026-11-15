"""Verify that pisco_qca train / val / test do not overlap.

Checks, for val and test against train (and val against test):
  question : same normalized question text
  doc start: same first 12 normalized context words (same source document)
  content  : >= 50% of the context's 8-word shingles appear in a single context of the other split

usage: python scripts/check_split_overlap.py
"""
import collections
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import norm

K = 8


def shingles(t):
    w = norm(t).split()
    return {hash(" ".join(w[i:i + K])) for i in range(max(0, len(w) - K + 1))}


def load(s):
    with open(os.path.join(ROOT, "data", "processed", f"pisco_qca_{s}.jsonl")) as f:
        return [json.loads(l) for l in f]


def main():
    data = {s: load(s) for s in ("train", "val", "test")}
    q = lambda x: re.sub(r"[^a-z0-9]", "", x["question"].lower())
    d = lambda x: " ".join(norm(x["context"]).split()[:12])
    for a, b in (("val", "train"), ("test", "train"), ("val", "test")):
        qs, ds = {q(x) for x in data[b]}, {d(x) for x in data[b]}
        # content: index the smaller split's shingles, stream the other
        small = [shingles(x["context"]) for x in data[a]]
        index = collections.defaultdict(list)
        for k, sh in enumerate(small):
            for h in sh:
                index[h].append(k)
        best = [0.0] * len(small)
        for x in data[b]:
            hits = collections.Counter(k for h in shingles(x["context"]) for k in index.get(h, ()))
            for k, c in hits.items():
                best[k] = max(best[k], c / max(1, len(small[k])))
        n = len(data[a])
        print(f"{a:4s} vs {b:5s}: question {sum(q(x) in qs for x in data[a]):4d}  "
              f"doc start {sum(d(x) in ds for x in data[a]):4d}  "
              f"content>=50% {sum(v >= 0.5 for v in best):4d}  (of {n})")


if __name__ == "__main__":
    main()
