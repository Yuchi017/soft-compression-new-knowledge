"""NQ-Swap accuracy on the filtered, truncated set.

NOTE: the same question can appear with several original contexts / answers (different NQ annotations),
so the original side is keyed by (question, original context), never by question alone.

closed_book : once per question, scored per row  -> known   : answers that row's original answer from memory
raw / pisco / oscar, in one model load:
  original context (once per distinct (question, org_context))
                                                -> org_acc : answers that row's original answer
  substituted context (once per row)            -> sub_acc : answers the substituted (in-context) answer
Accuracy = Match (a gold answer appears in the prediction, whole-word, normalized), on the full answer.

usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/run_nq_swap.py --method pisco [--limit 16]
out  : results/nq_swap/<method>.jsonl          (full run)
       results/_test/nq_swap/<method>.jsonl    (with --limit; never overwrites a full run)
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_nq_swap
from src.inference import METHODS, run_method
from src.metrics import match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    args = ap.parse_args()

    rows = load_nq_swap()[: args.limit]
    per_q = list({x["qid"]: x for x in rows}.values())  # closed-book: one call per question
    org_key = lambda x: (x["qid"], x["org_context"])
    per_ctx = list({org_key(x): x for x in rows}.values())  # one call per distinct original context
    out_dir = os.path.join(ROOT, "results", "_test" if args.limit else "", "nq_swap")
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{args.method}.jsonl")
    t0 = time.time()

    if args.method == "closed_book":
        preds = run_method("closed_book", [x["question"] for x in per_q], None, args.batch_size, args.max_new_tokens)
        cb = {x["qid"]: p for x, p in zip(per_q, preds)}
        known = 0
        with open(path, "w") as f:
            for x in rows:
                k = match(cb[x["qid"]], x["org_answers"])
                known += k
                f.write(json.dumps({"id": x["id"], "qid": x["qid"], "question": x["question"],
                                    "org_answers": x["org_answers"], "sub_answers": x["sub_answers"],
                                    "pred": cb[x["qid"]], "known": k,
                                    "sub_hit": match(cb[x["qid"]], x["sub_answers"])}, ensure_ascii=False) + "\n")
        print(f"closed_book: rows={len(rows)} questions={len(per_q)}  known={100 * known / len(rows):.1f}  "
              f"time={time.time() - t0:.0f}s  -> {out_dir}")
        return

    questions = [x["question"] for x in per_ctx] + [x["question"] for x in rows]
    docs = [x["org_context"] for x in per_ctx] + [x["sub_context"] for x in rows]
    preds = run_method(args.method, questions, docs, args.batch_size, args.max_new_tokens)
    assert len(preds) == len(per_ctx) + len(rows), (len(preds), len(per_ctx), len(rows))
    org_pred = {org_key(x): p for x, p in zip(per_ctx, preds[: len(per_ctx)])}
    sub_preds = preds[len(per_ctx):]

    n_org = n_sub = 0
    with open(path, "w") as f:
        for x, p in zip(rows, sub_preds, strict=True):
            op = org_pred[org_key(x)]
            org_ok, sub_ok = match(op, x["org_answers"]), match(p, x["sub_answers"])
            n_org += org_ok
            n_sub += sub_ok
            f.write(json.dumps({"id": x["id"], "qid": x["qid"], "question": x["question"],
                                "org_answers": x["org_answers"], "sub_answers": x["sub_answers"],
                                "org_pred": op, "sub_pred": p,
                                "org_acc": org_ok, "sub_acc": sub_ok}, ensure_ascii=False) + "\n")
    n = len(rows)
    print(f"{args.method}: rows={n} questions={len(per_q)} org_contexts={len(per_ctx)}  org_acc={100 * n_org / n:.1f}  "
          f"sub_acc={100 * n_sub / n:.1f}  time={time.time() - t0:.0f}s  -> {out_dir}")


if __name__ == "__main__":
    main()
