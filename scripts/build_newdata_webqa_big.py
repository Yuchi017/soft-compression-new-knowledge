"""Web QA training pool for the Web QA scaling curve: all usable Web QA-style training questions from both
generation batches (scripts/pipeline_newdata_gen.sh: 6,000 passages; scripts/pipeline_newdata_gen2.sh: 14,100),
same filter as scripts/build_newdata.py (judged valid, not marked non-standalone, answer in passage).
Order: the existing 5k set data/newdata/webqa_new.jsonl first (so its checkpoints match the 5k runs' data), then the
rest shuffled; the mix file adds the same number of old Wiki QA rows (first n of train.py's load_rows order).

usage (ragtrain env): python scripts/build_newdata_webqa_big.py
out  : data/newdata/webqa_newbig.jsonl, webqa_mixbig.jsonl, webqa_newbig_rest.jsonl (rows without teacher targets yet)
"""
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train import load_rows

N = os.path.join(ROOT, "data/newdata")


def usable(cand_path, judged_path):
    cand = {j["id"]: j for j in map(json.loads, open(cand_path))}
    out = []
    for j in map(json.loads, open(judged_path)):
        c = cand.get(j["id"])
        if not c or j.get("valid") is not True or j.get("standalone") is False or not c.get("question"):
            continue
        if c["answer"].lower() not in c["context"].lower():
            continue
        out.append({"id": "webtrain:" + c["id"], "question": c["question"], "context": c["context"],
                    "answers": [c["answer"]]})
    return out


def main():
    pool = usable(f"{N}/webqa_train_candidates.jsonl", f"{N}/webqa_train_judged.jsonl") + \
        usable(f"{N}/webqa_train_candidates2.jsonl", f"{N}/webqa_train_judged2.jsonl")
    first = [json.loads(l) for l in open(f"{N}/webqa_new.jsonl")]
    seen = {r["id"] for r in first}
    rest = [r for r in pool if r["id"] not in seen]
    rest = list({r["id"]: r for r in rest}.values())
    random.Random(0).shuffle(rest)
    new = first + rest
    old = load_rows(os.path.join(ROOT, "data/processed/pisco_qca_train.jsonl"), n=44800, seed=0)[:len(new)]
    old = [{"id": r["id"], "question": r["question"], "context": r["context"], "answers": r["answers"]} for r in old]
    mix = new + old
    random.Random(0).shuffle(mix)
    for name, rows in (("webqa_newbig", new), ("webqa_mixbig", mix), ("webqa_newbig_rest", rest)):
        p = f"{N}/{name}.jsonl"
        assert not os.path.exists(p), p
        with open(p, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    print(f"pool {len(pool)}; new {len(new)} (first {len(first)} + rest {len(rest)}); mix {len(mix)}")


if __name__ == "__main__":
    main()
