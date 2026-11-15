"""Show training progress of a CompressRAG run: losses (TensorBoard) and the periodic generation checks.

usage: python scripts/show_train.py ckpt/recon          (ragtrain env)
       python scripts/show_train.py ckpt/recon --sample 130   # print the saved rewrites of step 130
       python scripts/show_train.py ckpt/recon --export       # also write <out_dir>/train_log.tsv
"""
import argparse
import glob
import json
import os

from tensorboard.backend.event_processing.event_accumulator import EventAccumulator


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out_dir")
    ap.add_argument("--sample", type=int, default=None, help="print the generations saved at this step")
    ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--export", action="store_true", help="write the table to <out_dir>/train_log.tsv")
    args = ap.parse_args()

    if args.sample is not None:
        with open(os.path.join(args.out_dir, "samples", f"step-{args.sample}.jsonl")) as f:
            rows = [json.loads(l) for l in f]
        for r in rows[:args.n]:
            print(f"[score {r['score']:.2f}] Q: {r['question']}\n  ORIGINAL: {r['context']}\n  OUTPUT  : {r['pred']}\n")
        return

    runs = sorted(glob.glob(os.path.join(args.out_dir, "runs", "*")))
    ea = EventAccumulator(runs[-1])
    ea.Reload()
    tags = ea.Tags()["scalars"]
    train = {e.step: e.value for e in ea.Scalars("train/loss")}
    evals = {e.step: e.value for e in ea.Scalars("eval/loss")} if "eval/loss" in tags else {}
    checks = {}
    for path in glob.glob(os.path.join(args.out_dir, "samples", "step-*.jsonl")):
        with open(path) as f:
            s = [json.loads(l)["score"] for l in f]
        checks[int(path.rsplit("-", 1)[1].split(".")[0])] = sum(s) / len(s)

    steps = sorted(set(train) | set(evals) | set(checks))
    print(f"{'step':>5s} {'train loss':>10s} {'eval loss':>10s} {'gen score':>10s}")
    for step in steps:
        fmt = lambda d: f"{d[step]:10.3f}" if step in d else " " * 10
        print(f"{step:5d} {fmt(train)} {fmt(evals)} {fmt(checks)}")
    if args.export:
        path = os.path.join(args.out_dir, "train_log.tsv")
        with open(path, "w") as f:
            f.write("step\tloss\teval_loss\tgen_score\n")
            for step in steps:
                f.write("\t".join([str(step)] + [f"{d[step]:.6g}" if step in d else "" for d in (train, evals, checks)]) + "\n")
        print(f"-> {path}")


if __name__ == "__main__":
    main()
