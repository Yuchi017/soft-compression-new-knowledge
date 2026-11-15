"""Counterfactual (answer-substituted) passages, NQ-Swap style.

train: synthetic swaps from pisco_qca_train (answer -> a random answer of another question of the same coarse
       type: year / number / other; every occurrence replaced; no alias of the original answer may remain)
       + NQ-Swap rows whose passages overlap our training data (unusable for evaluation, fine for training).
val / test: NQ-Swap clean subset (data/processed/nq_swap_clean.jsonl), split by question, so no question of
       val/test appears in train.
Implausible substitutions are fine: the decoder is frozen in reconstruction training, and they force the
compressor to store the exact substituted string.

usage: python scripts/build_swap.py [--n_synthetic 20000] [--n_val_q 300]
out  : data/processed/swap_train.jsonl, nq_swap_val.jsonl, nq_swap_test.jsonl
       (fields: id, source, question, org_context, sub_context, org_answers, sub_answers, context = sub_context)
"""
import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import target_answer
from src.metrics import contains

YEAR = re.compile(r"^(1[0-9]{3}|20[0-9]{2})$")
NUMBER = re.compile(r"^[\d,.]+$")


def kind(a):
    return "year" if YEAR.match(a) else "number" if NUMBER.match(a) else "other"


def substitute(text, old, new):
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", new, text, flags=re.IGNORECASE)


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def write(path, rows):
    with open(path, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_synthetic", type=int, default=20000)
    ap.add_argument("--n_val_q", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    proc = os.path.join(ROOT, "data", "processed")

    # synthetic swaps from our training split
    base = jsonl(os.path.join(proc, "pisco_qca_train.jsonl"))
    pool = {}
    for x in base:
        a = target_answer(x)
        pool.setdefault(kind(a), []).append(a)
    rng.shuffle(base)
    synth = []
    for x in base:
        old = target_answer(x)
        new = rng.choice(pool[kind(old)])
        if contains(new, old) or contains(old, new):
            continue
        sub = substitute(x["context"], old, new)
        if sub == x["context"] or any(contains(sub, a) for a in x["answers"]) or not contains(sub, new):
            continue
        synth.append({"id": f"swap:{x['id']}", "source": f"synthetic_{x['source']}", "question": x["question"],
                      "org_context": x["context"], "sub_context": sub, "org_answers": x["answers"],
                      "sub_answers": [new], "context": sub})
        if len(synth) == args.n_synthetic:
            break

    # NQ-Swap: clean questions -> val/test, questions that only have contaminated rows -> train
    full, clean = jsonl(os.path.join(proc, "nq_swap.jsonl")), jsonl(os.path.join(proc, "nq_swap_clean.jsonl"))
    clean_ids, clean_q = {x["id"] for x in clean}, {x["qid"] for x in clean}
    nq_train = [{**x, "id": f"nq_swap:{x['id']}", "source": "nq_swap", "context": x["sub_context"]}
                for x in full if x["id"] not in clean_ids and x["qid"] not in clean_q]
    qids = sorted(clean_q)
    rng.shuffle(qids)
    val_q = set(qids[:args.n_val_q])
    val = [{**x, "source": "nq_swap", "context": x["sub_context"]} for x in clean if x["qid"] in val_q]
    test = [{**x, "source": "nq_swap", "context": x["sub_context"]} for x in clean if x["qid"] not in val_q]

    train = synth + nq_train
    rng.shuffle(train)
    write(os.path.join(proc, "swap_train.jsonl"), train)
    write(os.path.join(proc, "nq_swap_val.jsonl"), val)
    write(os.path.join(proc, "nq_swap_test.jsonl"), test)
    print(f"train {len(train)} (synthetic {len(synth)}, nq_swap contaminated {len(nq_train)})")
    print(f"val   {len(val)} rows / {len(val_q)} questions;  test {len(test)} rows / {len(qids) - len(val_q)} questions")
    print("kinds:", {k: sum(kind(x['org_answers'][0]) == k for x in synth) for k in ("year", "number", "other")})


if __name__ == "__main__":
    main()
