"""Export the questions a method got wrong (string match) on NQ, for manual reading.

Each entry also shows the raw-text answer and closed-book result, and the document, so it is easy to tell
"raw right, compressed wrong" (compression) from "raw also wrong" (question / reading problem).

usage: python scripts/export_errors.py [--methods pisco oscar pisco_rep5]
out  : results/review/nq_wrong_<method>.txt    (readable; raw-right cases first)
       results/review/nq_wrong_<method>.jsonl  (same content, one json per line)
"""
import argparse
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--methods", nargs="+", default=["pisco", "oscar", "pisco_rep5"])
    args = ap.parse_args()

    res = lambda m: {x["id"]: x for x in jsonl(os.path.join(ROOT, "results", "nq", f"{m}.jsonl"))}
    raw, cb = res("raw"), res("closed_book")
    doc = {x["id"]: x["passage"] for x in jsonl(os.path.join(ROOT, "data", "processed", "nq.jsonl"))}
    out_dir = os.path.join(ROOT, "results", "review")
    os.makedirs(out_dir, exist_ok=True)

    for m in args.methods:
        r = res(m)
        wrong = [i for i in r if not r[i]["match"]]
        # raw-right first (the cases that point at compression), then raw-wrong
        wrong.sort(key=lambda i: (not raw[i]["match"],))
        entries = [{"id": i, "question": r[i]["question"], "answers": r[i]["answers"], "pred": r[i]["pred"],
                    "raw_pred": raw[i]["pred"], "raw_match": raw[i]["match"],
                    "closed_book_match": cb[i]["match"], "document": doc[i]} for i in wrong]
        n_rr = sum(e["raw_match"] for e in entries)

        with open(os.path.join(out_dir, f"nq_wrong_{m}.jsonl"), "w") as f:
            for e in entries:
                f.write(json.dumps(e, ensure_ascii=False) + "\n")
        with open(os.path.join(out_dir, f"nq_wrong_{m}.txt"), "w") as f:
            f.write(f"NQ, method = {m}: {len(entries)} wrong by string match (of {len(r)})\n"
                    f"  part A: raw right, {m} wrong = {n_rr}   (compression suspects)\n"
                    f"  part B: raw also wrong       = {len(entries) - n_rr}\n"
                    f"closed-book: Y = model already knows the answer without the document\n\n")
            for k, e in enumerate(entries):
                if k == 0 or (k == n_rr):
                    f.write("=" * 100 + "\n" + ("PART A: raw right, compressed wrong" if e["raw_match"]
                                                  else "PART B: raw also wrong") + "\n" + "=" * 100 + "\n\n")
                f.write(f"[{k + 1}] {e['question']}\n")
                f.write(f"  gold        : {' / '.join(e['answers'])}\n")
                f.write(f"  closed-book : {'Y' if e['closed_book_match'] else 'N'}\n")
                f.write(f"  {m:<12}: {e['pred']}\n")
                f.write(f"  raw ({'right' if e['raw_match'] else 'wrong'}) : {e['raw_pred']}\n")
                f.write(f"  document    : {e['document']}\n\n")
        print(f"{m}: {len(entries)} wrong (raw right {n_rr}, raw wrong {len(entries) - n_rr}) "
              f"-> results/review/nq_wrong_{m}.txt / .jsonl")


if __name__ == "__main__":
    main()
