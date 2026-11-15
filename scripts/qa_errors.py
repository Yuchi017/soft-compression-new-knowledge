"""Why does a QA system fail on a question? Attribute each error to distortion of the passage or not.

For a QA system that reads vectors V (e.g. setup C reads the frozen recon/step-1400 vectors, original or refined),
the reconstruction from the SAME vectors (recon_eval, frozen generator) tells whether the gold answer is still
recoverable from V. Every question falls in one class:
  correct     : the system answers it
  hard        : wrong, and the uncompressed generator is wrong too (not caused by compression)
  distortion  : wrong, uncompressed right, the answer is lost in the reconstruction from V
  readout     : wrong, uncompressed right, the answer survives in the reconstruction (information there, not used)

usage: python scripts/qa_errors.py --test qca_test --sys "C=<qa_eval jsonl>:<recon_eval jsonl>" --sys ...
out  : results/qa_errors_<test>.tsv (counts per system) and transitions between consecutive systems
"""
import argparse
import json
import os
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CLASSES = ["correct", "hard", "distortion", "readout"]


def load(path, key):
    return {r["id"]: r[key] for r in map(json.loads, open(os.path.join(ROOT, path)))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", default="qca_test")
    ap.add_argument("--upper", default="ckpt/Qwen3.5-4B_Qwen3.5-4B/uncompressed/qa_eval/qca_test.jsonl")
    ap.add_argument("--sys", action="append", required=True, help="name=<qa_eval jsonl>:<recon_eval jsonl>")
    args = ap.parse_args()
    upper = load(args.upper, "match")

    labels, rows = {}, []
    for spec in args.sys:
        name, paths = spec.split("=", 1)
        qa_path, rec_path = paths.split(":")
        qa, kept = load(qa_path, "match"), load(rec_path, "answer_kept")
        assert set(qa) == set(upper) == set(kept), name
        lab = {i: "correct" if qa[i] else "hard" if not upper[i] else "distortion" if not kept[i] else "readout"
               for i in qa}
        labels[name] = lab
        c = Counter(lab.values())
        n_lost = sum(not k for k in kept.values())
        rows.append([name] + [c[k] for k in CLASSES] + [n_lost])
        print(f"{name:14s} " + "  ".join(f"{k}={c[k]}" for k in CLASSES) + f"   answer lost in recon: {n_lost}")

    names = list(labels)
    for a, b in zip(names, names[1:]):
        t = Counter((labels[a][i], labels[b][i]) for i in labels[a])
        print(f"{a} -> {b}: " + "  ".join(f"{x}->{y}={v}" for (x, y), v in sorted(t.items()) if x != y))

    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    out = os.path.join(ROOT, "results", f"qa_errors_{args.test}.tsv")
    with open(out, "w") as f:
        f.write("system\t" + "\t".join(CLASSES) + "\tanswer_lost_in_recon\n")
        for r in rows:
            f.write("\t".join(map(str, r)) + "\n")
    print(f"-> {os.path.relpath(out, ROOT)}")


if __name__ == "__main__":
    main()
