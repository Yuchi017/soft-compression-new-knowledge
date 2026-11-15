"""Recall of the non-entity words in reconstructions (tab:recon, row "Other words"), from existing recon_eval rewrites.
Same definition as scripts/masked_recon_check.py: clipped bag of words over the words outside entity spans, recall
per passage, averaged over passages. usage (ragtrain env): python scripts/other_word_recall.py
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from masked_recon_check import score, split_passage

Q, L = "ckpt/Qwen3.5-4B_Qwen3.5-4B", "ckpt/Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"
RUNS = {"qwen8": f"{Q}/recon/step-1400", "qwen24": f"{Q}/recon_mem24/final", "llama8": f"{L}/recon/step-1400"}
out = {}
for name, ck in RUNS.items():
    for ds in ("qca_test", "finefineweb_test"):
        rec = []
        for l in open(os.path.join(ROOT, ck, "recon_eval", f"{ds}.jsonl")):
            r = json.loads(l)
            _, rest = split_passage(r["context"])
            if sum(rest.values()):
                _, have = score(r["rewrite"], [], rest)
                rec.append(sum(have.values()) / sum(rest.values()))
        out[f"{name}/{ds}"] = round(sum(rec) / len(rec), 3)
        print(name, ds, out[f"{name}/{ds}"], len(rec), flush=True)
json.dump(out, open(os.path.join(ROOT, "results/other_word_recall.json"), "w"), indent=1)
