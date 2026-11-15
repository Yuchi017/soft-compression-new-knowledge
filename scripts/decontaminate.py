"""Remove eval items whose context overlaps any training context (in place, keeps a .bak).

An eval item is contaminated if >= --thr of its 8-word shingles appear in a single training context
(covers exact duplicates and reposted web text that document-level splitting cannot catch).

usage: python scripts/decontaminate.py --eval data/processed/finefineweb_test.jsonl \
           --train data/processed/finefineweb_train.jsonl data/processed/pisco_qca_train.jsonl
"""
import argparse
import collections
import json
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import norm


def shingles(t, k=8):
    w = norm(t).split()
    return {hash(" ".join(w[i:i + k])) for i in range(max(0, len(w) - k + 1))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--thr", type=float, default=0.5)
    args = ap.parse_args()

    for path in args.eval:
        with open(path) as f:
            rows = [json.loads(l) for l in f]
        sh = [shingles(r["context"]) for r in rows]
        index = collections.defaultdict(list)
        for k, s in enumerate(sh):
            for h in s:
                index[h].append(k)
        bad = set()
        for tp in args.train:
            with open(tp) as f:
                for line in f:
                    hits = collections.Counter(k for h in shingles(json.loads(line)["context"]) for k in index.get(h, ()))
                    bad |= {k for k, c in hits.items() if c / max(1, len(sh[k])) >= args.thr}
        shutil.copy(path, path + ".bak")
        with open(path, "w") as f:
            for k, r in enumerate(rows):
                if k not in bad:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"{path}: removed {len(bad)}/{len(rows)} contaminated items (backup: {path}.bak)")


if __name__ == "__main__":
    main()
