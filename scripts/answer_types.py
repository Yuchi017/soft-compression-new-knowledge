"""How many gold answers are named entities? (2026-11-12) For each test set, an answer counts as an entity if it
matches (normalized, whole string) a spaCy en_core_web_sm entity of its passage, or of the answer string itself;
numbers/dates are counted separately. Also reports the refinement gain split by answer type for the PISCO-like
8-vector model (match, K=10).
usage (ragtrain env): python scripts/answer_types.py     out: results/answer_types.json
"""
import json
import os
import sys
from collections import Counter

import spacy

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from recon_eval import gold
from src.metrics import norm

nlp = spacy.load("en_core_web_sm")
D, CK = "data/processed", "ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final/qa_eval"
SETS = [("Wiki", "pisco_qca_test1000.jsonl", "qca_test"), ("Swap-Sub", "qca_swap_v2_test1000.jsonl", "swap2_sub"),
        ("Fresh", "fresh_test1000.jsonl", "fresh1000"), ("Web QA", "webqa5v2_test1000.jsonl", "webqa2n1000")]
NUM = {"DATE", "TIME", "CARDINAL", "QUANTITY", "MONEY", "PERCENT", "ORDINAL"}


def kind(answers, passage):
    ents = {norm(e.text): e.label_ for e in nlp(passage).ents}
    for a in answers:
        lab = ents.get(norm(a))
        if lab is None:
            de = list(nlp(a).ents)
            lab = de[0].label_ if len(de) == 1 and norm(de[0].text) == norm(a) else None
        if lab:
            return "number/date" if lab in NUM else "named entity"
    return "other"


out = {}
for name, f, ev in SETS:
    rows = [json.loads(l) for l in open(os.path.join(D, f))]
    kinds = {}
    for r in rows:
        ans = gold(r, "context")[0] if "sub_answers" in r else r["answers"]
        ans = [ans] if isinstance(ans, str) else ans
        kinds[r.get("id")] = kind([a for a in ans if a], r["context"])
    c = Counter(kinds.values())
    res = {"n": len(rows), "share": {k: round(v / len(rows), 3) for k, v in c.items()}}
    base, ref = (os.path.join(CK, f"{ev}{s}.jsonl") for s in ("", "_refk10"))
    if os.path.exists(base) and os.path.exists(ref):
        b = [json.loads(l) for l in open(base)]
        rf = [json.loads(l) for l in open(ref)]
        if len(b) == len(rows) == len(rf):
            for k in c:
                idx = [i for i, r in enumerate(rows) if kinds[r.get("id")] == k]
                res.setdefault("gain", {})[k] = {"n": len(idx), "compressed": round(sum(b[i]["match"] for i in idx) / len(idx), 3),
                                                 "refined": round(sum(rf[i]["match"] for i in idx) / len(idx), 3)}
    out[name] = res
    print(name, json.dumps(res))
json.dump(out, open("results/answer_types.json", "w"), indent=1)
