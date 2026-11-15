"""Collect <ckpt>/recon_eval/*.summary.json of several checkpoints into one table (also results/recon_tests.tsv).

usage: python scripts/summarize_recon.py <ckpt> [<ckpt> ...]
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["token_f1", "entity_recall", "name_recall", "number_recall", "answer_kept", "org_leak"]
TESTS = ["qca_test", "finefineweb_test", "swap_org", "swap_sub",
         "entswap_qca_org", "entswap_qca_sub", "entswap_ff_org", "entswap_ff_sub"]

rows = []
for ck in sys.argv[1:]:
    for t in TESTS:
        path = os.path.join(ck, "recon_eval", f"{t}.summary.json")
        if os.path.exists(path):
            m = json.load(open(path))["metrics"]
            rows.append([os.path.relpath(ck, os.path.join(ROOT, "ckpt")), t] + [m[k]["mean"] if k in m else None for k in KEYS])
fmt = lambda v: f"{v:.3f}" if v is not None else "-"
print(f"{'checkpoint':48s} {'test':18s} " + " ".join(f"{k:>13s}" for k in KEYS))
for r in rows:
    print(f"{r[0]:48s} {r[1]:18s} " + " ".join(f"{fmt(v):>13s}" for v in r[2:]))
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
with open(os.path.join(ROOT, "results", "recon_tests.tsv"), "w") as f:
    f.write("\t".join(["checkpoint", "test"] + KEYS) + "\n")
    for r in rows:
        f.write("\t".join(r[:2] + [fmt(v) for v in r[2:]]) + "\n")
print("-> results/recon_tests.tsv")
