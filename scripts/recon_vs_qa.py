"""Does the reconstruction probe and the QA probe fail on the same passages?

Pairs, per passage, recon_eval's answer_kept (the gold answer survives in the rewrite) with qa_eval's match
(the question is answered correctly from the same compressed vectors) -> 2x2 table, plus examples per cell.
On substituted passages (swap_sub) the answer is a counterfactual entity, so "lost in the rewrite but answered"
cannot come from parametric memory or guessing.

usage: python scripts/recon_vs_qa.py --recon ckpt/.../recon/step-1400 --qa ckpt/.../qa_C_from1400/final --test qca_test swap_sub
out: results/recon_vs_qa_<test>.tsv (per passage) and a printed table
"""
import argparse
import json
import os
import random

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load(path):
    with open(path) as f:
        return {r["id"]: r for r in map(json.loads, f)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--recon", required=True, help="ckpt with recon_eval/<test>.jsonl")
    ap.add_argument("--qa", required=True, help="ckpt with qa_eval/<test>.jsonl")
    ap.add_argument("--test", nargs="+", default=["qca_test", "swap_sub"])
    ap.add_argument("--examples", type=int, default=3)
    args = ap.parse_args()

    for test in args.test:
        rec = load(os.path.join(args.recon, "recon_eval", f"{test}.jsonl"))
        qa = load(os.path.join(args.qa, "qa_eval", f"{test}.jsonl"))
        ids = [i for i in rec if i in qa and "answer_kept" in rec[i]]
        cells = {(k, a): [] for k in (1, 0) for a in (1, 0)}
        for i in ids:
            cells[(int(rec[i]["answer_kept"]), int(qa[i]["match"]))].append(i)
        n = len(ids)
        print(f"\n== {test}: {n} passages (rows: answer kept in rewrite, cols: QA correct)")
        print(f"{'':>12}{'QA right':>14}{'QA wrong':>14}")
        for k, name in ((1, "kept"), (0, "lost")):
            print(f"{name:>12}" + "".join(f"{len(cells[(k, a)]):>8} ({len(cells[(k, a)]) / n:5.1%})" for a in (1, 0)))
        lost = len(cells[(0, 1)]) + len(cells[(0, 0)])
        if lost:
            print(f"  answered although lost in the rewrite: {len(cells[(0, 1)])}/{lost} = {len(cells[(0, 1)]) / lost:.1%}")
        if "org_leak" in next(iter(qa.values())):
            leak = [i for i in cells[(0, 0)] if qa[i].get("org_leak")]
            print(f"  lost + wrong cases where QA wrote the ORIGINAL answer (memory): {len(leak)}")

        os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
        with open(os.path.join(ROOT, "results", f"recon_vs_qa_{test}.tsv"), "w") as f:
            f.write("id\tanswer_kept\tqa_match\tgold\tqa_pred\n")
            for i in ids:
                f.write(f"{i}\t{int(rec[i]['answer_kept'])}\t{int(qa[i]['match'])}\t{' | '.join(qa[i]['gold'])[:80]}\t"
                        f"{qa[i]['pred'].replace(chr(9), ' ').replace(chr(10), ' ')}\n")

        rng = random.Random(0)
        for (k, a), title in (((0, 1), "LOST in rewrite, QA RIGHT"), ((1, 0), "KEPT in rewrite, QA WRONG")):
            for i in rng.sample(cells[(k, a)], min(args.examples, len(cells[(k, a)]))):
                print(f"\n  [{title}] {i}\n    Q: {qa[i]['question']}\n    gold: {qa[i]['gold'][:3]}  QA: {qa[i]['pred']}"
                      f"\n    passage: {rec[i]['context'][:300]}\n    rewrite: {rec[i]['rewrite'][:300]}")


if __name__ == "__main__":
    main()
