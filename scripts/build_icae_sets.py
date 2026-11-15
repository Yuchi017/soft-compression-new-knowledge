"""Multi-passage inputs for ICAE (scripts/icae_eval.py): the gold passage among BM25 distractors.

ICAE v2 compresses every input of up to 512 tokens into 128 memory slots, so a single 128-token passage would not be
compressed at all. Each question therefore gets the gold passage plus distractors (in random order, gold position
fixed by seed), which icae_eval.py concatenates and truncates to 512 Mistral tokens (~4x compression, ICAE's own
ratio). Distractors never contain a gold (or, for counterfactual sets, the original) answer.
  fresh, webqa : the distractors of the existing top-5 sets (scripts/build_fresh5.py, scripts/build_webqa5.py)
  swap         : BM25 over the passages of our test split (pisco_qca_test), excluding the source question's passage
  nqswap       : BM25 over the NQ-Swap substituted passages, excluding the question's own
usage: python3 scripts/build_icae_sets.py
out  : data/processed/icae_{swap,nqswap,fresh,webqa}.jsonl {id, question, answers, [org_answers], context, contexts,
       gold_pos}
"""
import ast
import json
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from build_webqa5 import BM25, norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/processed")
K = 3  # distractors per question (gold + 3 fill 512 Mistral tokens)


def J(name):
    return [json.loads(l) for l in open(os.path.join(D, name))]


def as_list(x):
    return ast.literal_eval(x) if isinstance(x, str) else x


def with_distractors(rows, pool, rng, own_key):
    index = BM25(pool)
    out = []
    for r in rows:
        bad = [norm(a) for a in as_list(r["answers"]) + as_list(r.get("org_answers", []))]
        own = norm(r[own_key])[:200]
        dis, seen = [], {own}
        for i in index.search(r["question"]):
            key = norm(pool[i])[:200]
            if key in seen or any(b and b in norm(pool[i]) for b in bad):
                continue
            seen.add(key)
            dis.append(i)
            if len(dis) == K:
                break
        k = rng.randrange(K + 1)
        ctx = [pool[i] for i in dis]
        ctx.insert(k, r["context"])
        out.append({**r, "contexts": ctx, "gold_pos": k})
    return out


def main():
    rng = random.Random(0)
    sets = {}
    swap = J("pisco_gold_swap.jsonl")
    sets["swap"] = with_distractors(swap, [r["context"] for r in J("pisco_qca_test.jsonl")], rng, "context")
    nq = J("pisco_gold_nqswap.jsonl")
    sets["nqswap"] = with_distractors(nq, [r["sub_context"] for r in J("nq_swap.jsonl")], rng, "context")
    for name, f in (("fresh", "fresh5_test.jsonl"), ("webqa", "webqa5v2_test1000.jsonl")):
        rows = []
        for r in J(f):
            g = r["gold_pos"]
            dis, seen = [], {norm(r["context"])[:200]}
            for j, c in enumerate(r["contexts"]):
                if j != g and norm(c)[:200] not in seen and len(dis) < K:
                    seen.add(norm(c)[:200])
                    dis.append(c)
            k = rng.randrange(K + 1)
            dis.insert(k, r["context"])
            rows.append({**r, "contexts": dis, "gold_pos": k})
        sets[name] = rows
    for name, rows in sets.items():
        keep = ("id", "question", "answers", "org_answers", "context", "contexts", "gold_pos")
        with open(os.path.join(D, f"icae_{name}.jsonl"), "w") as f:
            for r in rows:
                r = {k: r[k] for k in keep if k in r}
                r["answers"] = as_list(r["answers"])
                if "org_answers" in r:
                    r["org_answers"] = as_list(r["org_answers"])
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(name, len(rows))


if __name__ == "__main__":
    main()
