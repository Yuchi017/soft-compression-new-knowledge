"""Error types of reconstruction: what happened to each entity of the original that the rewrite lost.

Word-level alignment (difflib) of original vs rewrite; the rewrite span aligned to a lost entity is classified:
  omitted   : nothing aligned (the words were dropped)
  number    : entity has digits and the aligned span has different digits (402 -> 40, 1965 -> 1966)
  spelling  : aligned span looks like the entity (character similarity >= 0.5: Wolfhard -> Haviland)
  replaced  : aligned span is something else (John Buck Co. -> John Cooper)
Also compares checkpoints on the same passages: are the same entities lost?

usage: python scripts/recon_errors.py --test qca_test <ckpt> [<ckpt> ...]
out  : results/recon_errors_<test><tag>.tsv (one row per lost entity per checkpoint)
"""
import argparse
import difflib
import json
import os
import re
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import NAME_TYPES, NUMBER_TYPES, _words, contains_entity

KINDS = ["omitted", "number", "spelling", "replaced"]


def aligned_span(orig_words, rew_words, start, end):
    """Rewrite words aligned to orig_words[start:end]."""
    sm = difflib.SequenceMatcher(a=orig_words, b=rew_words, autojunk=False)
    out = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if i2 <= start or i1 >= end:
            continue
        if tag == "equal":
            out += rew_words[j1 + max(start, i1) - i1: j1 + min(end, i2) - i1]
        elif tag == "replace":
            out += rew_words[j1:j2]
    return out


def classify(context, rewrite, ent):
    ow, rw, ew = _words(context).split(), _words(rewrite).split(), _words(ent).split()
    start = next((i for i in range(len(ow)) if ow[i:i + len(ew)] == ew), None)
    if start is None:
        return "replaced", ""
    span = " ".join(aligned_span(ow, rw, start, start + len(ew)))
    if not span:
        return "omitted", ""
    if re.search(r"\d", ent) and re.sub(r"\D", "", span) != re.sub(r"\D", "", _words(ent)):
        return "number", span
    if difflib.SequenceMatcher(a=_words(ent), b=span).ratio() >= 0.5:
        return "spelling", span
    return "replaced", span


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="qca_test")
    ap.add_argument("--tag", default="", help="suffix of the output file")
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_args()

    lost, out_rows = {}, []
    for ck in args.ckpts:
        name = os.path.relpath(ck, os.path.join(ROOT, "ckpt")).split("/", 1)[1]
        rows = [json.loads(l) for l in open(os.path.join(ck, "recon_eval", f"{args.test}.jsonl"))]
        from src.compress.recon_metrics import entities
        ents = entities([r["context"] for r in rows])
        kinds, n_ent, lost[name] = Counter(), 0, set()
        for i, (r, es) in enumerate(zip(rows, ents)):
            for txt, lab in es:
                n_ent += 1
                if contains_entity(r["rewrite"], txt):
                    continue
                k, span = classify(r["context"], r["rewrite"], txt)
                kinds[k] += 1
                lost[name].add((i, txt))
                out_rows.append([name, i, lab, k, txt, span])
        tot = sum(kinds.values())
        print(f"{name:28s} lost {tot}/{n_ent} ({tot / n_ent:.1%})  " +
              "  ".join(f"{k}={kinds[k]} ({kinds[k] / tot:.0%})" for k in KINDS))
        by_group = Counter(("name" if r[2] in NAME_TYPES else "number" if r[2] in NUMBER_TYPES else "other", r[3])
                           for r in out_rows if r[0] == name)
        for g in ("name", "number"):
            t = sum(v for (gg, _), v in by_group.items() if gg == g)
            print(f"{'':28s}   {g:6s} lost {t:4d}: " + "  ".join(f"{k}={by_group[(g, k)] / t:.0%}" for k in KINDS))

    names = list(lost)
    base = names[0]
    for other in names[1:]:
        a, b = lost[base], lost[other]
        print(f"{base} vs {other}: lost by both {len(a & b)}, only {base} {len(a - b)} (fixed), "
              f"only {other} {len(b - a)} (new);  overlap {len(a & b) / len(a | b):.0%} of the union")
    if len(names) > 2:
        common = set.intersection(*lost.values())
        print(f"lost by all {len(names)}: {len(common)}  ({len(common) / len(lost[base]):.0%} of {base}'s errors)")

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    path = os.path.join(ROOT, "results", f"recon_errors_{args.test}{args.tag}.tsv")
    with open(path, "w") as f:
        f.write("checkpoint\tpassage\ttype\tkind\tentity\trewrite_span\n")
        for r in out_rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"-> {os.path.relpath(path, ROOT)}")


if __name__ == "__main__":
    main()
