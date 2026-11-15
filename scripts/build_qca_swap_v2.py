"""Counterfactual test passages, v2 of scripts/build_qca_swap.py (test split only; v1 files are kept).

Fixes three problems found in qca_swap_test1000 (v1):
  1. partial aliases left: a full-name answer was replaced but standalone surname mentions stayed
     ("Daniel Lissing" -> "Caroline Gillmer", yet "In 2016, Lissing appeared ...");
  2. casing: substitutes came from (often lower-cased) answer lists ("directed by john milton");
  3. type mismatch from spaCy errors on the answer ("Tock" (a dog) tagged GPE -> "liberia").
v2:
  - old / new strings are entity SURFACE forms as written in their passages (keeps casing); capitalization of
    old and new must agree;
  - PERSON names with >= 2 tokens: standalone mentions of the old surname are replaced by the new surname;
  - no content token of the old answer (capitalized, > 3 chars, not a function word) may remain in the passage;
  - a substitute string is used for at most MAX_USE passages (v1 reused frequent answers many times);
  - the substitute must be re-detected by spaCy in the new passage with the same entity type;
  - --n_test candidates are written (more than needed); an LLM judge (scripts/judge_swap.py) checks fluency /
    entity kind, and the final 1000 are taken from the accepted ones (aligned qca_test1000 items first).
usage: python scripts/build_qca_swap_v2.py
out  : data/processed/qca_swap_v2_candidates.jsonl (same fields as v1, plus "aligned")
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
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from build_qca_swap import jsonl, write
from src.compress.data import target_answer
from src.compress.recon_metrics import _nlp, _words
from src.metrics import contains

FUNCTION = {"the", "of", "and", "in", "on", "at", "for", "de", "la", "le", "von", "van", "der", "del", "da", "di",
            "du", "city", "county", "new", "saint", "university", "river", "north", "south", "east", "west", "united",
            "states", "kingdom", "national", "international", "january", "february", "march", "april", "may", "june",
            "july", "august", "september", "october", "november", "december"}


def content_tokens(s):
    return [t for t in re.findall(r"[A-Za-z][\w'.-]*\w|[A-Za-z]", s) if len(t) > 3 and t[0].isupper()
            and t.lower() not in FUNCTION]


def replace(text, old, new):
    """Case-sensitive whole-word replacement of every occurrence."""
    return re.sub(rf"(?<!\w){re.escape(old)}(?!\w)", lambda _: new, text)


def typed(rows):
    """[(row, surface form of the answer entity in the passage, NER type)]."""
    out = []
    for x, doc in zip(rows, _nlp().pipe((x["context"] for x in rows), batch_size=256, n_process=8)):
        a = target_answer(x)
        ents = [e for e in doc.ents if _words(e.text) == _words(a)]
        if ents:
            out.append((x, ents[0].text, ents[0].label_))
    return out


def substitute(x, old, new, lab):
    sub = replace(x["context"], old, new)
    o, n = old.split(), new.split()
    if lab == "PERSON" and len(o) >= 2 and len(n) >= 2:
        sub = replace(sub, o[-1], n[-1])  # standalone surname mentions (incl. possessives)
    return sub


MAX_USE = 2  # a substitute string is used for at most this many passages
used = Counter()


def build(items, pool_items, rng, tries, n):
    pool = {}
    for _, a, lab in pool_items:
        pool.setdefault(lab, []).append(a)
    cands = []
    for x, old, lab in items:
        for new in rng.sample(pool[lab], min(tries, len(pool[lab]))):
            if used[new] >= MAX_USE:
                continue
            if contains(new, old) or contains(old, new) or old[:1].isupper() != new[:1].isupper():
                continue
            sub = substitute(x, old, new, lab)
            if sub == x["context"] or not contains(sub, new) or any(contains(sub, a) for a in x["answers"]):
                continue
            if any(re.search(rf"(?<!\w){re.escape(t)}(?!\w)", sub) for t in content_tokens(old)):
                continue  # part of the original answer is still there
            cands.append((x, old, new, lab, sub))
            used[new] += 1
            break
        if len(cands) >= n:
            break
    # the substitute must be recognized, with the same type, in its new passage
    out = []
    for (x, old, new, lab, sub), doc in zip(cands, _nlp().pipe((c[4] for c in cands), batch_size=256, n_process=8)):
        if any(_words(e.text) == _words(new) and e.label_ == lab for e in doc.ents):
            out.append({"id": f"swap:{x['id']}", "source": x["source"], "question": x["question"],
                        "org_context": x["context"], "sub_context": sub, "org_answers": x["answers"],
                        "sub_answers": [new], "org_span": old, "ner": lab, "context": sub})
    return out, len(cands)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_test", type=int, default=1800, help="candidates to write (the judge drops some)")
    ap.add_argument("--tries", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    p = lambda name: os.path.join(ROOT, "data", "processed", f"{name}.jsonl")
    t1000 = jsonl(p("pisco_qca_test1000"))
    ids = {x["id"] for x in t1000}
    rest = [x for x in jsonl(p("pisco_qca_test")) if x["id"] not in ids]
    rng.shuffle(rest)
    first, others = typed(t1000), typed(rest)
    a, na = build(first, first + others, rng, args.tries, len(first))
    b, nb = build(others, first + others, rng, args.tries, args.n_test - len(a))
    for r in a:
        r["aligned"] = True
    for r in b:
        r["aligned"] = False
    rows = a + b
    write(p("qca_swap_v2_candidates"), rows)
    print(f"entity answers: {len(first)} aligned + {len(others)} other test items")
    print(f"aligned: {na} substituted -> {len(a)} pass the type check; other: {nb} -> {len(b)}")
    print("types: " + "  ".join(f"{k}={v}" for k, v in Counter(r["ner"] for r in rows).most_common(10)))


if __name__ == "__main__":
    main()
