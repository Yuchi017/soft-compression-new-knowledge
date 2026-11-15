"""Does refinement make the reader read more certainly? Joins the reader's teacher-forced scores
(scripts/reader_margin.py) without and with refinement with the QA outcomes (scripts/qa_eval.py).

Groups by QA match (unrefined -> refined): stay right, fixed, broken, stay wrong. Fixed and stay-wrong questions are
split by where the answer was before refinement (as in scripts/qa_errors.py): distortion = lost in the rewrite from
the start vectors, readout = kept there but answered wrong, hard = wrong with the raw passage too.
Per group: median lp_gold before / after and of the paired change, ent1 change, share with the gold first token
ranked first, and (substituted sets) the change of margin = lp_gold - lp_org. Also P(fixed) by quartile of the
start lp_gold among questions wrong before refinement (is the gain at the decision boundary?).
by_start: the same changes grouped only by the state BEFORE refinement (no selection on the outcome), with exact
sign tests. Without --recon (readers whose vectors the original generator cannot rewrite, e.g. PISCO-like) the
wrong questions are not split into distortion / readout / hard.
  readout questions gaining lp_gold  -> refinement helps reading, not only storage
  ent1 falling also on broken / stay-wrong questions -> generic sharpening, not evidence-specific

usage: python scripts/refine_confidence.py --name wiki --qa <qa_eval/{x,x_refk10}.jsonl stem> \
         --margin <reader_margin/{x,x_refk10}.jsonl stem> --recon <recon_eval/x.jsonl> --upper <uncompressed qa_eval/x.jsonl>
out: results/refine_confidence/<name>.json
"""
import argparse
import json
import math
import os
from statistics import median

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, path)))}


def med(xs):
    xs = [x for x in xs if x is not None]
    return round(median(xs), 3) if xs else None


def sign_p(d):
    """exact two-sided sign test of paired changes (zeros dropped)"""
    pos, neg = sum(x > 0 for x in d), sum(x < 0 for x in d)
    n, k = pos + neg, min(pos, neg)
    if n == 0:
        return 1.0
    lp = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) - n * math.log(2) for i in range(k + 1)]
    top = max(lp)
    return min(1.0, 2 * math.exp(top) * sum(math.exp(x - top) for x in lp))


def change(ids, m0, m1, key):
    d = [m1[i][key] - m0[i][key] for i in ids if m0[i][key] is not None and m1[i][key] is not None]
    if not d:
        return None
    return {"median": round(median(d), 3), "share_up": round(sum(x > 0 for x in d) / len(d), 3), "p": sign_p(d)}


def stats(ids, m0, m1):
    d = lambda k: [m1[i][k] - m0[i][k] for i in ids if m0[i][k] is not None and m1[i][k] is not None]
    out = {"n": len(ids),
           "lp_gold": [med(m0[i]["lp_gold"] for i in ids), med(m1[i]["lp_gold"] for i in ids)],
           "d_lp_gold": med(d("lp_gold")), "d_ent1": med(d("ent1")),
           "top1": [round(sum(m0[i]["rank1"] == 1 for i in ids) / max(len(ids), 1), 3),
                    round(sum(m1[i]["rank1"] == 1 for i in ids) / max(len(ids), 1), 3)]}
    if any(m0[i]["margin"] is not None for i in ids):
        out["margin"] = [med(m0[i]["margin"] for i in ids), med(m1[i]["margin"] for i in ids)]
        out["d_margin"] = med(d("margin"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--qa", required=True, help="stem: <stem>.jsonl unrefined, <stem>_refk10.jsonl refined")
    ap.add_argument("--margin", required=True, help="stem, same convention")
    ap.add_argument("--recon", default=None, help="recon_eval jsonl of the start vectors (answer_kept)")
    ap.add_argument("--upper", required=True, help="qa_eval jsonl of the uncompressed reader")
    ap.add_argument("--suffix", default="_refk10")
    args = ap.parse_args()
    q0, q1 = load(args.qa + ".jsonl"), load(args.qa + args.suffix + ".jsonl")
    m0, m1 = load(args.margin + ".jsonl"), load(args.margin + args.suffix + ".jsonl")
    kept = {i: r["answer_kept"] for i, r in load(args.recon).items()} if args.recon else None
    upper = {i: r["match"] for i, r in load(args.upper).items()}
    ids = sorted(set(q0) & set(q1) & set(m0) & set(m1) & set(upper) & (set(kept) if kept else set(q0)))
    assert len(ids) == len(q0), (len(ids), len(q0))

    def where(i):
        if not upper[i]:
            return "hard"
        if kept is None:
            return "wrong"
        return "distortion" if not kept[i] else "readout"
    groups = {"stay_right": [], "fixed": [], "broken": [], "stay_wrong": []}
    for i in ids:
        a, b = q0[i]["match"], q1[i]["match"]
        groups["stay_right" if a and b else "fixed" if b else "broken" if a else "stay_wrong"].append(i)
    res = {"n": len(ids), "groups": {g: stats(v, m0, m1) for g, v in groups.items()}}
    kinds = ("distortion", "readout", "hard") if kept else ("wrong", "hard")
    for g in ("fixed", "stay_wrong"):
        for w in kinds:
            sub = [i for i in groups[g] if where(i) == w]
            res["groups"][f"{g}:{w}"] = stats(sub, m0, m1)

    by_start = {}
    for w in ("right",) + kinds:
        sub = [i for i in ids if (w == "right") == bool(q0[i]["match"]) and (w == "right" or where(i) == w)]
        by_start[w] = {"n": len(sub), "changed": sum(bool(q1[i]["match"]) != bool(q0[i]["match"]) for i in sub),
                       **{f"d_{k}": change(sub, m0, m1, k) for k in ("lp_gold", "ent1", "margin")}}
    res["by_start"] = by_start

    wrong = sorted((i for i in ids if not q0[i]["match"]), key=lambda i: m0[i]["lp_gold"])
    k = len(wrong) // 4
    res["p_fixed_by_start_lp_quartile"] = [
        {"lp_gold_range": [round(m0[c[0]]["lp_gold"], 2), round(m0[c[-1]]["lp_gold"], 2)], "n": len(c),
         "p_fixed": round(sum(bool(q1[i]["match"]) for i in c) / len(c), 3)}
        for c in (wrong[j * k:(j + 1) * k if j < 3 else None] for j in range(4))]

    out = os.path.join(ROOT, "results", "refine_confidence", f"{args.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    for g, s in res["groups"].items():
        print(f"{g:22s} {json.dumps(s)}")
    for g, s_ in res["by_start"].items():
        print(f"by_start:{g:12s} {json.dumps(s_)}")
    print("P(fixed) by start lp_gold quartile:", json.dumps(res["p_fixed_by_start_lp_quartile"]))
    print("->", os.path.relpath(out, ROOT))


if __name__ == "__main__":
    main()
