"""Does what refinement restores in the reconstruction predict what the reader gains, question by question?
Joins scripts/recon_signal.py (original generator, teacher-forced) with scripts/reader_margin.py (the QA reader,
teacher-forced) and the QA outcomes (scripts/qa_eval.py), without and with refinement.

  d_ans    : change of the answer tokens' mean log-probability inside the passage (reconstruction side)
  d_ce     : change of the passage cross-entropy (the loss refinement minimizes; negative = better)
  d_reader : change of the reader's mean log-probability of the gold answer
Spearman correlations of d_reader with d_ans and with -d_ce, over all questions and over those wrong before
refinement, plus the partial correlation controlling for the reader's start log-probability (questions it is less
sure of have more room to gain). Swap sets also correlate the generator's margin change (answer - original answer)
with the reader's. P(fixed) by tercile of d_ans among questions wrong before refinement.

usage: python scripts/recon_reader_link.py --name <out> --signal results/recon_signal/<x>.jsonl \
         --margin <reader_margin stem> --qa <qa_eval stem>
out: results/recon_reader_link/<name>.json
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    return {r["id"]: r for r in map(json.loads, open(os.path.join(ROOT, path)))}


def ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):  # average ranks for ties
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    sab = sum((x - ma) * (y - mb) for x, y in zip(a, b))
    sa = sum((x - ma) ** 2 for x in a) ** .5
    sb = sum((y - mb) ** 2 for y in b) ** .5
    return sab / (sa * sb) if sa and sb else float("nan")


def spearman(a, b):
    return pearson(ranks(a), ranks(b))


def partial_spearman(a, b, z):
    """rank correlation of a and b after removing the linear effect of z's ranks from each"""
    ra, rb, rz = ranks(a), ranks(b), ranks(z)

    def resid(y):
        mz, my = sum(rz) / len(rz), sum(y) / len(y)
        beta = sum((p - mz) * (q - my) for p, q in zip(rz, y)) / sum((p - mz) ** 2 for p in rz)
        return [q - my - beta * (p - mz) for p, q in zip(rz, y)]

    return pearson(resid(ra), resid(rb))


def corr_block(ids, sig, m0, m1):
    ids = [i for i in ids if sig[i]["ans_start"] is not None and sig[i]["ans_ref"] is not None]
    d_ans = [sig[i]["ans_ref"] - sig[i]["ans_start"] for i in ids]
    d_ce = [sig[i]["ce_start"] - sig[i]["ce_ref"] for i in ids]  # positive = reconstruction improved
    d_rd = [m1[i]["lp_gold"] - m0[i]["lp_gold"] for i in ids]
    z = [m0[i]["lp_gold"] for i in ids]
    out = {"n": len(ids),
           "rho_ans": round(spearman(d_ans, d_rd), 3), "rho_ce": round(spearman(d_ce, d_rd), 3),
           "partial_rho_ans": round(partial_spearman(d_ans, d_rd, z), 3),
           "partial_rho_ce": round(partial_spearman(d_ce, d_rd, z), 3)}
    sw = [i for i in ids if sig[i].get("org_start") is not None and sig[i].get("org_ref") is not None
          and m0[i]["margin"] is not None and m1[i]["margin"] is not None]
    if sw:
        g = [(sig[i]["ans_ref"] - sig[i]["org_ref"]) - (sig[i]["ans_start"] - sig[i]["org_start"]) for i in sw]
        r = [m1[i]["margin"] - m0[i]["margin"] for i in sw]
        out["rho_margin"] = round(spearman(g, r), 3)
        out["n_margin"] = len(sw)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--signal", required=True)
    ap.add_argument("--margin", required=True, help="stem: <stem>.jsonl unrefined, <stem>_refk10.jsonl refined")
    ap.add_argument("--qa", required=True, help="stem, same convention")
    args = ap.parse_args()
    sig = load(args.signal)
    m0, m1 = load(args.margin + ".jsonl"), load(args.margin + "_refk10.jsonl")
    q0, q1 = load(args.qa + ".jsonl"), load(args.qa + "_refk10.jsonl")
    ids = sorted(set(sig) & set(m0) & set(m1) & set(q0) & set(q1))
    assert len(ids) == len(q0), (len(ids), len(q0))
    wrong = [i for i in ids if not q0[i]["match"]]
    res = {"all": corr_block(ids, sig, m0, m1), "wrong_before": corr_block(wrong, sig, m0, m1)}
    w = sorted((i for i in wrong if sig[i]["ans_start"] is not None and sig[i]["ans_ref"] is not None),
               key=lambda i: sig[i]["ans_ref"] - sig[i]["ans_start"])
    k = len(w) // 3
    res["p_fixed_by_d_ans_tercile"] = [
        {"d_ans_range": [round(sig[c[0]]["ans_ref"] - sig[c[0]]["ans_start"], 2),
                         round(sig[c[-1]]["ans_ref"] - sig[c[-1]]["ans_start"], 2)],
         "n": len(c), "p_fixed": round(sum(bool(q1[i]["match"]) for i in c) / len(c), 3)}
        for c in (w[j * k:(j + 1) * k if j < 2 else None] for j in range(3))]
    out = os.path.join(ROOT, "results", "recon_reader_link", f"{args.name}.json")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    json.dump(res, open(out, "w"), indent=1)
    print(args.name, json.dumps(res))


if __name__ == "__main__":
    main()
