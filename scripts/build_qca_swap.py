"""Counterfactual (answer-substituted) passages built only from our own pisco_qca splits, NQ-Swap style.

The passage's gold answer (target_answer) must be a named entity of the passage (spaCy en_core_web_sm, whole-string
match); it is replaced by the answer of another question of the SAME split with the SAME NER type (PERSON->PERSON,
GPE->GPE, DATE->DATE, ...). Every occurrence is replaced and no alias of the original answer may remain; up to
--tries candidates per passage. Passages whose answer is not an entity are skipped.
  train    : pisco_qca_train -> --n_train rows (candidates and substitutes from the first --train_pool shuffled rows)
  val      : pisco_qca_val   -> every passage that can be substituted
  test1000 : pisco_qca_test1000 passages first (aligned with qca_test), then filled from the rest of pisco_qca_test
Substitutes come from the same split, so no val/test string is ever a training substitute target.

usage: python scripts/build_qca_swap.py
out  : data/processed/qca_swap_{train,val,test1000}.jsonl
       (fields: id, source, question, org_context, sub_context, org_answers, sub_answers, ner, context = sub_context)
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import target_answer
from src.compress.recon_metrics import _nlp, _words
from src.metrics import contains


def substitute(text, old, new):
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, flags=re.IGNORECASE)


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def write(path, rows):
    with open(path, "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")


def typed(rows):
    """[(row, answer, NER type)] for rows whose answer is an entity of the passage."""
    out = []
    for x, doc in zip(rows, _nlp().pipe((x["context"] for x in rows), batch_size=256, n_process=8)):
        a = target_answer(x)
        labs = [e.label_ for e in doc.ents if _words(e.text) == _words(a)]
        if labs:
            out.append((x, a, labs[0]))
    return out


def build(items, pool_items, rng, tries, n=None):
    pool = {}
    for _, a, lab in pool_items:
        pool.setdefault(lab, []).append(a)
    out = []
    for x, old, lab in items:
        for new in rng.sample(pool[lab], min(tries, len(pool[lab]))):
            if contains(new, old) or contains(old, new):
                continue
            sub = substitute(x["context"], old, new)
            if sub == x["context"] or any(contains(sub, a) for a in x["answers"]) or not contains(sub, new):
                continue
            out.append({"id": f"swap:{x['id']}", "source": x["source"], "question": x["question"],
                        "org_context": x["context"], "sub_context": sub, "org_answers": x["answers"],
                        "sub_answers": [new], "ner": lab, "context": sub})
            break
        if n and len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_train", type=int, default=20580)
    ap.add_argument("--train_pool", type=int, default=60000)
    ap.add_argument("--n_test", type=int, default=1000)
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    p = lambda name: os.path.join(ROOT, "data", "processed", f"{name}.jsonl")

    train = jsonl(p("pisco_qca_train"))
    rng.shuffle(train)
    train = typed(train[:args.train_pool])
    val = typed(jsonl(p("pisco_qca_val")))
    t1000 = jsonl(p("pisco_qca_test1000"))
    ids = {x["id"] for x in t1000}
    rest = [x for x in jsonl(p("pisco_qca_test")) if x["id"] not in ids]
    rng.shuffle(rest)
    test_first, test_rest = typed(t1000), typed(rest)

    test = build(test_first, test_first + test_rest, rng, args.tries)
    n_aligned = len(test)
    test += build(test_rest, test_first + test_rest, rng, args.tries, args.n_test - len(test))
    splits = {"train": build(train, train, rng, args.tries, args.n_train),
              "val": build(val, val, rng, args.tries), "test1000": test}
    for name, rows in splits.items():
        write(p(f"qca_swap_{name}"), rows)
        print(f"{name:9s} {len(rows):6d} rows  " + "  ".join(f"{k}={v}" for k, v in Counter(x["ner"] for x in rows).most_common(8)))
    print(f"test1000: {n_aligned} passages shared with pisco_qca_test1000, {len(test) - n_aligned} filled from pisco_qca_test")


if __name__ == "__main__":
    main()
