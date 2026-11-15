"""Five-passage versions of our Wikipedia QA splits (2026-11-12): every row of pisco_qca_{train,val,test1000}.jsonl
gets `contexts` = PISCO's own five retrieved documents for that question (data/pisco_finetuning_data, `docs`, in
PISCO's order), as PISCO is trained and evaluated. `context` (the gold passage) and `doc_rank` are kept.
usage (ragtrain env): python scripts/build_pisco_top5.py [--check]
out: data/processed/pisco_qca_train_top5.jsonl, pisco_qca_val_top5.jsonl, wiki5_test.jsonl
     --check: rebuild train / val in memory and compare with the existing files instead of writing them
"""
import argparse
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = os.path.join(ROOT, "data/processed")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    fs = sorted(glob.glob(os.path.join(ROOT, "data/pisco_finetuning_data/data/*.parquet")))
    df = pd.concat([pd.read_parquet(f, columns=["q_id", "docs"]) for f in fs])
    docs = {q: list(d) for q, d in zip(df.q_id, df.docs)}
    for src, out in (("pisco_qca_train", "pisco_qca_train_top5"), ("pisco_qca_val", "pisco_qca_val_top5"),
                     ("pisco_qca_test1000", "wiki5_test")):
        rows = [json.loads(l) for l in open(os.path.join(P, src + ".jsonl"))]
        lines = [json.dumps({**r, "contexts": docs[r["id"]]}, ensure_ascii=False) + "\n" for r in rows]
        path = os.path.join(P, out + ".jsonl")
        if args.check and out != "wiki5_test":
            same = os.path.exists(path) and open(path).read() == "".join(lines)
            print(out, "identical to the existing file" if same else "DIFFERS from the existing file")
            continue
        open(path, "w").writelines(lines)
        gold_in = sum(any(r["context"][:80] in d for d in docs[r["id"]]) for r in rows)
        print(out, len(rows), "rows; gold passage among the five:", gold_in)


if __name__ == "__main__":
    main()
