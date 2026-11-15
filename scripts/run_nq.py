"""NQ accuracy: closed_book / raw / pisco / oscar on the filtered, truncated NQ dev set.

usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/run_nq.py --method pisco [--limit 16]
out  : results/nq/<method>.jsonl          (full run)
       results/_test/nq/<method>.jsonl    (with --limit; never overwrites a full run)
"""
import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.data import load_nq
from src.inference import METHODS, run_method
from src.metrics import exact_match, match


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--batch_size", type=int, default=32)
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--repeat", type=int, default=1, help="feed the same document N times (compressed methods only)")
    args = ap.parse_args()

    data = load_nq()[: args.limit]
    t0 = time.time()
    preds = run_method(args.method, [x["question"] for x in data], [x["passage"] for x in data],
                       args.batch_size, args.max_new_tokens, args.repeat)

    out_dir = os.path.join(ROOT, "results", "_test" if args.limit else "", "nq")
    os.makedirs(out_dir, exist_ok=True)
    n_match = n_em = 0
    name = args.method + (f"_rep{args.repeat}" if args.repeat > 1 else "")
    with open(os.path.join(out_dir, f"{name}.jsonl"), "w") as f:
        for x, p in zip(data, preds):
            m, em = match(p, x["answers"]), exact_match(p, x["answers"])
            n_match += m
            n_em += em
            f.write(json.dumps({"id": x["id"], "question": x["question"], "answers": x["answers"],
                                "pred": p, "match": m, "em": em}, ensure_ascii=False) + "\n")
    n = len(data)
    print(f"{name}: n={n}  Match={100 * n_match / n:.1f}  EM={100 * n_em / n:.1f}  "
          f"time={time.time() - t0:.0f}s  -> {out_dir}")


if __name__ == "__main__":
    main()
