"""Main results (tab:main2) on the items the strict check keeps (scripts/strict_check.py), next to all items.

For every system and set: raw passage, compressed, refined accuracy and the McNemar test of refined vs compressed,
on all items and on the clean subset (same per-question outputs, no rerun).
usage: python3 scripts/clean_subset_eval.py
out  : results/clean_subset.json (and a printed table)
"""
import json
import math
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
J = lambda p: [json.loads(l) for l in open(os.path.join(ROOT, p))]
Q, L = "ckpt/Qwen3.5-4B_Qwen3.5-4B", "ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"
NAME = {"swap": "swap2_sub", "webqa": "webqa2n1000", "fresh": "fresh1000"}


def mcnemar(a, b):
    n1 = sum(1 for x, y in zip(a, b) if not x and y)
    n2 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n1 + n2
    p = min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n1, n2) + 1)) / 2 ** n) if n else 1.0
    return n1, n2, p


def systems(s):
    """name -> {id: (raw, compressed, refined)}"""
    out = {}
    for tag, path, key in (("PISCO", f"results/pisco_gold/{s}_k50.jsonl", "pisco"),
                           ("xRAG", f"results/xrag_gold/{s}_lr3_k20.jsonl", "xrag")):
        out[tag] = {r["id"]: (r["upper_bergen_ok"], r[f"{key}_bergen_ok"], r[f"{key}_ref_bergen_ok"]) for r in J(path)}
    for bb, M in (("Qwen", Q), ("Llama", L)):
        raw = {r["id"]: r["match"] for r in J(f"{M}/uncompressed/qa_eval/{NAME[s]}.jsonl")}
        for tag, reg in (("ICAE-like", "qa_B_distill_from1400"), ("PISCO-like", "qa_D_distill_from1400")):
            c = {r["id"]: r["match"] for r in J(f"{M}/{reg}/final/qa_eval/{NAME[s]}.jsonl")}
            f = {r["id"]: r["match"] for r in J(f"{M}/{reg}/final/qa_eval/{NAME[s]}_refk10.jsonl")}
            out[f"{bb} {tag}"] = {i: (raw[i], c[i], f[i]) for i in c}
    return out


def main():
    res = {}
    for s in ("swap", "fresh", "webqa"):
        clean = {r["id"] for r in J(f"data/processed/strict_{s}.jsonl") if r["clean"]}
        for name, d in systems(s).items():
            for subset, ids in (("all", list(d)), ("clean", [i for i in d if i in clean])):
                rows = [d[i] for i in ids]
                n = len(rows)
                raw, comp, ref = (sum(r[k] for r in rows) / n for k in range(3))
                n1, n2, p = mcnemar([r[1] for r in rows], [r[2] for r in rows])
                res[f"{s}|{name}|{subset}"] = {"n": n, "raw": raw, "compressed": comp, "refined": ref,
                                              "fixed": n1, "broken": n2, "p": p,
                                              "recovered": (ref - comp) / (raw - comp) if raw > comp else None}
    json.dump(res, open(os.path.join(ROOT, "results/clean_subset.json"), "w"), indent=1)
    for k, v in res.items():
        print(f"{k:32s} n={v['n']:4d} raw {v['raw']:.3f} comp {v['compressed']:.3f} -> {v['refined']:.3f} "
              f"(+{v['fixed']}/-{v['broken']}, p={v['p']:.1g})"
              + (f" rec {v['recovered']:.0%}" if v["recovered"] is not None else ""))


if __name__ == "__main__":
    main()
