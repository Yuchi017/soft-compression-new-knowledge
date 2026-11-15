"""Compare Web QA v3 pilot recipes: per prompt version x passage variant, with and without the entity filter (>= 3
distinct named entities, spaCy) and the anchor-in-question check. Usable = answer span in passage, answer not in
question, (anchor in question), judge says standalone (scripts/judge_standalone.py).
usage (ragtrain env): python scripts/webqa_v3_compare.py 2 4 5
"""
import json
import sys

import spacy

nlp = spacy.load("en_core_web_sm")
L = ("PERSON", "ORG", "GPE", "WORK_OF_ART", "EVENT", "PRODUCT", "FAC", "LAW", "LOC", "NORP")
P = {json.loads(l)["id"]: json.loads(l) for l in open("data/webqa_v3/pilot_passages.jsonl")}
ENT = {i: len({e.text for e in nlp(p["context"]).ents if e.label_ in L}) for i, p in P.items()}
for v in sys.argv[1:]:
    G = {json.loads(l)["id"]: json.loads(l) for l in open(f"data/webqa_v3/pilot_gen_v{v}.jsonl")}
    J = {json.loads(l)["id"]: json.loads(l) for l in open(f"data/webqa_v3/pilot_judge_v{v}.jsonl")}
    for var in ("first", "mid", "titlemid"):
        for filt in (False, True):
            ids = [i for i in G if P[i]["variant"] == var and (not filt or ENT[i] >= 3)]
            n = len(ids)
            if not n:
                continue
            skip = sum(bool(G[i].get("skip")) for i in ids)
            def ok(i, need_anchor):
                g = G[i]
                if g.get("skip") or not g.get("in_passage") or g.get("answer_in_question"):
                    return False
                if need_anchor:
                    a = (g.get("anchor") or "").lower()
                    if not a or a not in g["question"].lower():
                        return False
                return J.get(i, {}).get("standalone") is True
            u1 = sum(ok(i, False) for i in ids); u2 = sum(ok(i, True) for i in ids)
            print(f"v{v} {var:8s} {'ent>=3' if filt else 'all   '} passages {n:3d} skip {skip / n:4.0%} | usable {u1 / n:4.0%}"
                  f" | + anchor check {u2 / n:4.0%} of passages, {u2 / max(n - skip, 1):4.0%} of questions")
