"""Training sets for the "train on the new data" baseline (scripts/pipeline_newdata_train.sh).

new: up to --n questions of the new kind, from training splits only
  swap  : data/processed/qca_swap_train.jsonl (counterfactual passages of our train split; gold = the substitute)
  webqa : data/newdata/webqa_train_judged.jsonl (Web QA-style questions on FineFineWeb TRAIN documents; kept as for
          the test set: judged valid and not marked non-standalone, answer in the passage)
old: the first --n rows of the original QA training data in train.py's order (load_rows(n=44800, seed=0)), whose
     distillation targets already exist
Writes data/newdata/{task}_{new,mix}.jsonl (mix = new + old, shuffled) with {id, question, context, answers};
the rows are passed whole to train.py (--n_train unset keeps the file order).

usage (ragtrain env): python scripts/build_newdata.py --task swap
"""
import argparse
import ast
import json
import os
import random
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from train import load_rows

D = os.path.join(ROOT, "data/processed")
N = os.path.join(ROOT, "data/newdata")


def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["swap", "webqa"], required=True)
    ap.add_argument("--n", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    if args.task == "swap":
        rows = [json.loads(l) for l in open(os.path.join(D, "qca_swap_train.jsonl"))]
        new = [{"id": r["id"], "question": r["question"], "context": r["context"], "answers": as_list(r["sub_answers"])}
               for r in rows]
    else:
        cand = {j["id"]: j for j in map(json.loads, open(os.path.join(N, "webqa_train_candidates.jsonl")))}
        new = []
        for j in map(json.loads, open(os.path.join(N, "webqa_train_judged.jsonl"))):
            c = cand.get(j["id"])
            if not c or j.get("valid") is not True or j.get("standalone") is False or not c.get("question"):
                continue
            if c["answer"].lower() not in c["context"].lower():
                continue
            new.append({"id": "webtrain:" + c["id"], "question": c["question"], "context": c["context"],
                        "answers": [c["answer"]]})
    rng.shuffle(new)
    new = new[:args.n]
    old = load_rows(os.path.join(D, "pisco_qca_train.jsonl"), n=44800, seed=0)[:len(new)]
    old = [{"id": r["id"], "question": r["question"], "context": r["context"], "answers": r["answers"]} for r in old]
    mix = new + old
    rng.shuffle(mix)
    for name, rs in (("new", new), ("mix", mix)):
        with open(os.path.join(N, f"{args.task}_{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rs)
    print(f"{args.task}: new {len(new)}, mix {len(mix)}")


if __name__ == "__main__":
    main()
