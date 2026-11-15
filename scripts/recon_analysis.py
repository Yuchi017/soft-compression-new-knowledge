"""Reconstruction analysis v2: ROUGE-L, entity recall AND precision, and a finer error taxonomy.

Fixes over scripts/recon_errors.py (whose outputs are kept as they are):
  - accents are folded before matching ("Fernandez" = "fernández"); such entities count as kept
  - words the rewrite inserts inside an entity are part of its aligned span ("First Fleet of 11 British")
  - "spelling" is decided per differing word, so "Dan Melia" -> "Dan Ryan" is a partial replacement, not a typo

Error kinds of a lost entity (original words E, aligned rewrite words S):
  omitted         : S is empty
  number          : E has digits and the digits of S differ (1965 -> 1966, 402 -> 40)
  insertion       : every word of E is in S, S adds words inside it
  partial_drop    : some words of E are missing, S adds nothing ("Monte Carlo Casino" -> "Monte Carlo")
  spelling        : each missing word of E has a look-alike in S (character ratio >= 0.7: Graziadei -> Grazioli)
  partial_replace : some words of E kept, others replaced by different words ("Dan Melia" -> "Dan Ryan")
  replaced        : no word of E kept and no look-alike ("Catholics" -> "those")

Entity recall / precision are averaged over passages (as in scripts/recon_eval.py).
Entity precision: entities spaCy finds in the REWRITE that occur in the original (1 - precision = invented entities).
ROUGE-L: F-measure of the longest common subsequence of lowercased words.

usage: python scripts/recon_analysis.py --test qca_test --label step-1400 <ckpt> --label mem24 <ckpt2> ...
out  : results/recon_analysis_<test><tag>.tsv (metrics per checkpoint), results/recon_errors_v2_<test><tag>.tsv (lost entities)
"""
import argparse
import difflib
import json
import os
import re
import sys
import unicodedata
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import NAME_TYPES, NUMBER_TYPES, _nlp, entity_spans, token_f1
from src.metrics import norm

KINDS = ["omitted", "number", "insertion", "partial_drop", "spelling", "partial_replace", "replaced"]
GROUPS = {"near miss": ["number", "spelling"], "partial": ["insertion", "partial_drop", "partial_replace"],
          "replaced": ["replaced"], "omitted": ["omitted"]}
LOOKALIKE = 0.7


def fold(t):
    t = "".join(c for c in unicodedata.normalize("NFKD", t) if not unicodedata.combining(c))
    return " ".join(re.sub(r"[^\w]+", " ", t.lower()).split())


def contains(text, ent):
    e = fold(ent)
    return bool(e) and f" {e} " in f" {fold(text)} "


def rouge_l(pred, ref):
    p, r = fold(pred).split(), fold(ref).split()
    if not p or not r:
        return 0.0
    prev = [0] * (len(r) + 1)
    for a in p:
        cur = [0]
        for j, b in enumerate(r):
            cur.append(prev[j] + 1 if a == b else max(prev[j + 1], cur[j]))
        prev = cur
    lcs = prev[-1]
    return 0.0 if lcs == 0 else 2 * lcs / (len(p) + len(r))


def aligned_span(ow, rw, start, end):
    """Rewrite words aligned to ow[start:end], including words inserted strictly inside the entity."""
    out = []
    for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(a=ow, b=rw, autojunk=False).get_opcodes():
        if tag == "insert":
            if start < i1 < end:
                out += rw[j1:j2]
        elif i2 > start and i1 < end:
            if tag == "equal":
                out += rw[j1 + max(start, i1) - i1: j1 + min(end, i2) - i1]
            elif tag == "replace":
                out += rw[j1:j2]
    return out


def classify(context, rewrite, ent):
    ow, rw, ew = fold(context).split(), fold(rewrite).split(), fold(ent).split()
    start = next((i for i in range(len(ow)) if ow[i:i + len(ew)] == ew), None)
    if start is None:
        return "replaced", ""
    sw = aligned_span(ow, rw, start, start + len(ew))
    span = " ".join(sw)
    if not sw:
        return "omitted", span
    if re.search(r"\d", ent) and re.sub(r"\D", "", span) != re.sub(r"\D", "", fold(ent)):
        return "number", span
    missing = [w for w in ew if w not in sw]
    new = [w for w in sw if w not in ew]
    if not missing:
        return "insertion", span
    if not new:
        return "partial_drop", span
    if all(max(difflib.SequenceMatcher(a=m, b=n).ratio() for n in new) >= LOOKALIKE for m in missing):
        return "spelling", span
    if len(missing) < len(ew):
        return "partial_replace", span
    return "replaced", span


def macro(per_passage, gs):
    """Mean over passages that have entities of these groups (as recon_eval.py reports entity recall)."""
    vals = [sum(c[g, "hit"] for g in gs) / sum(c[g, "n"] for g in gs) for c in per_passage if sum(c[g, "n"] for g in gs)]
    return sum(vals) / len(vals)


def group(lab):
    return "name" if lab in NAME_TYPES else "number"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="qca_test")
    ap.add_argument("--label", action="append", required=True)
    ap.add_argument("--tag", default="", help="suffix of the output files")
    ap.add_argument("ckpts", nargs="+")
    args = ap.parse_intermixed_args()
    assert len(args.label) == len(args.ckpts)
    nlp = _nlp()

    metric_rows, err_rows = [], []
    for label, ck in zip(args.label, args.ckpts):
        rows = [json.loads(l) for l in open(os.path.join(ck, "recon_eval", f"{args.test}.jsonl"))]
        ctx, rew = [r["context"] for r in rows], [r["rewrite"] for r in rows]
        rec, prec, kinds = [], [], Counter()  # per passage: Counter of (group, n / hit)
        for i, (c, w, cdoc, wdoc) in enumerate(zip(ctx, rew, nlp.pipe(ctx), nlp.pipe(rew))):
            rec.append(Counter())
            prec.append(Counter())
            for txt, lab in sorted({(c[a:b], lab) for a, b, lab in entity_spans(c, cdoc) if norm(c[a:b])}):
                g = group(lab)
                kept = contains(w, txt)
                rec[-1][g, "n"] += 1
                rec[-1][g, "hit"] += kept
                if not kept:
                    k, span = classify(c, w, txt)
                    kinds[k] += 1
                    err_rows.append([label, i, lab, k, txt, span])
            for txt, lab in sorted({(w[a:b], lab) for a, b, lab in entity_spans(w, wdoc) if norm(w[a:b])}):
                g = group(lab)
                prec[-1][g, "n"] += 1
                prec[-1][g, "hit"] += contains(c, txt)
        n = len(rows)
        m = {"label": label, "n": n,
             "token_f1": sum(token_f1(w, c) for w, c in zip(rew, ctx)) / n,
             "rouge_l": sum(rouge_l(w, c) for w, c in zip(rew, ctx)) / n}
        for g in ("all", "name", "number"):
            gs = ("name", "number") if g == "all" else (g,)
            m[f"recall_{g}"] = macro(rec, gs)
            m[f"precision_{g}"] = macro(prec, gs)
        tot = sum(kinds.values())
        m["lost"] = tot
        for k in KINDS:
            m[k] = kinds[k]
        metric_rows.append(m)
        print(f"{label:16s} F1 {m['token_f1']:.3f}  ROUGE-L {m['rouge_l']:.3f}  "
              f"entity recall {m['recall_all']:.3f} (name {m['recall_name']:.3f}, number {m['recall_number']:.3f})  "
              f"precision {m['precision_all']:.3f} (name {m['precision_name']:.3f}, number {m['precision_number']:.3f})")
        print(f"{'':16s} lost {tot}: " + "  ".join(f"{k}={kinds[k]} ({kinds[k] / max(1, tot):.0%})" for k in KINDS))
        print(f"{'':16s} groups: " + "  ".join(
            f"{g}={sum(kinds[k] for k in ks) / max(1, tot):.0%}" for g, ks in GROUPS.items()))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"recon_analysis_{args.test}{args.tag}.tsv")
    with open(out, "w") as f:
        cols = list(metric_rows[0])
        f.write("\t".join(cols) + "\n")
        for m in metric_rows:
            f.write("\t".join(f"{m[c]:.4f}" if isinstance(m[c], float) else str(m[c]) for c in cols) + "\n")
    err = os.path.join(ROOT, "results", f"recon_errors_v2_{args.test}{args.tag}.tsv")
    with open(err, "w") as f:
        f.write("checkpoint\tpassage\ttype\tkind\tentity\trewrite_span\n")
        for r in err_rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"-> {os.path.relpath(out, ROOT)}, {os.path.relpath(err, ROOT)}")


if __name__ == "__main__":
    main()
