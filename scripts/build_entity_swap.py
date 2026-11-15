"""Random-entity substitution, the same rule for any passage set (familiar Wikipedia vs less familiar web text).

Per passage: pick one random named entity (spaCy en_core_web_sm; name-like or number-like types with digits, see usable()) and
replace every occurrence with another entity of the SAME type drawn from the same file. The original must no
longer appear, the substitute must appear, and neither may contain the other. Passages without a usable entity
are skipped. Field names follow the counterfactual QA files, so recon_eval reports
answer_kept (= substituted entity kept) and org_leak (= original entity written back).

usage: python scripts/build_entity_swap.py --data data/processed/finefineweb_test1000.jsonl --out data/processed/finefineweb_entswap_test1000.jsonl
"""
import argparse
import json
import os
import random
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import _nlp, contains_entity
from src.metrics import contains

NAME = {"PERSON", "ORG", "GPE", "LOC", "NORP", "FAC", "PRODUCT", "EVENT", "WORK_OF_ART"}
NUMBER = {"DATE", "TIME", "CARDINAL", "MONEY", "PERCENT"}  # QUANTITY left out: units rarely match


def usable(text, lab):
    """Filters NER noise: number-like entities must contain digits ("next year", "two" are skipped);
    no immediately repeated words (title duplication such as "Hecuba Hecuba")."""
    w = text.lower().split()
    if len(text) < 2 or any(a == b for a, b in zip(w, w[1:])):
        return False
    return lab in NAME or (lab in NUMBER and any(c.isdigit() for c in text))


def substitute(text, old, new):
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text, flags=re.IGNORECASE)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--tries", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    rows = [json.loads(l) for l in open(args.data)]

    ents = [[(e.text, e.label_) for e in doc.ents if usable(e.text, e.label_)]
            for doc in _nlp().pipe((x["context"] for x in rows), batch_size=256)]
    pool = {}
    for es in ents:
        for t, lab in es:
            pool.setdefault(lab, []).append(t)

    out = []
    for x, es in zip(rows, ents):
        rng.shuffle(es)
        done = None
        for old, lab in es:
            for new in rng.sample(pool[lab], min(args.tries, len(pool[lab]))):
                if contains(new, old) or contains(old, new):
                    continue
                sub = substitute(x["context"], old, new)
                if sub == x["context"] or contains_entity(sub, old) or not contains_entity(sub, new):
                    continue
                done = {"id": f"entswap:{x['id']}", "source": x.get("source"), "domain": x.get("domain"),
                        "org_context": x["context"], "sub_context": sub, "org_answers": [old],
                        "sub_answers": [new], "ner": lab, "context": sub}
                break
            if done:
                break
        if done:
            out.append(done)

    with open(args.out, "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    from collections import Counter
    print(f"{args.out}: {len(out)}/{len(rows)} passages  " +
          "  ".join(f"{k}={v}" for k, v in Counter(x["ner"] for x in out).most_common(8)))


if __name__ == "__main__":
    main()
