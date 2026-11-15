"""Does background refinement slow down query answering? (2026-11-12)
Reader = PISCO-like 8-vector model with its LoRA merged (as in latency_merged.py). Query latency (prefill and e2e with
16 generated tokens) for top 5 / top 20 passages, batch 1 / 16, (a) alone, (b) while scripts/bg_refine_loop.py refines
passages on the same GPU. Also the background worker's throughput alone vs while queries run.
usage: CUDA_VISIBLE_DEVICES=1 python scripts/interference.py
out: results/interference.json
"""
import json
import os
import subprocess
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from latency_merged import CK, prompt, left_pad, measure
from src.compress.data import Collator
from src.compress.model import CompressRAG, MEM

LOG = "results/interference_bg.log"


def bg_rate(since):
    vals = [float(l.split()[1]) for l in open(LOG) if float(l.split()[0]) >= since]
    return sum(vals) / len(vals) if vals else None


def main():
    rows = [json.loads(l) for l in open("data/processed/pisco_qca_test1000.jsonl")][:16 * 20 + 16]
    qs, pool = rows[:16], rows[16:]
    model = CompressRAG.load(CK[8]).cuda().eval()
    tok, col = model.tok, Collator(model, "recon")
    with torch.no_grad():
        ctx = [{"context": r["context"], "question": "", "answers": [""]} for r in pool]
        mem = torch.cat([model.compress(*[x.cuda() for x in (b["comp_ids"], b["comp_mask"])])
                         for b in (col(ctx[i:i + 16]) for i in range(0, len(ctx), 16))])
    model.model.delete_adapter("compressor")
    model.model.set_adapter("decoder")
    lm = model.model.merge_and_unload().eval()
    mem_id = tok.convert_tokens_to_ids(MEM)
    inputs = {}
    for k in (5, 20):
        for bs in (1, 16):
            seqs = [prompt(tok, "\n".join([MEM * 8] * k), qs[j]["question"]) for j in range(bs)]
            vecs = [mem[(j * k + torch.arange(k)) % len(mem)].reshape(k * 8, -1) for j in range(bs)]
            ids, att = left_pad(tok, seqs)
            e = lm.get_input_embeddings()(ids).masked_scatter((ids == mem_id).unsqueeze(-1),
                                                              torch.stack(vecs).to(torch.bfloat16))
            inputs[f"top{k}_bs{bs}"] = (ids, att, e)
    out = {"alone": {}, "with_bg_refine": {}}
    for key, (ids, att, e) in inputs.items():
        pre, gen = measure(lm, tok, ids, att, emb=e)
        out["alone"][key] = {"prefill_s": pre, "e2e_s": gen}
        print("alone", key, out["alone"][key], flush=True)
    # background worker: warm up, measure its throughput alone, then while queries run
    if os.path.exists(LOG):
        os.remove(LOG)
    bg = subprocess.Popen([sys.executable, "scripts/bg_refine_loop.py", "--log", LOG], env=os.environ.copy(),
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        while not os.path.exists(LOG) or sum(1 for _ in open(LOG)) < 3:
            if bg.poll() is not None:
                raise RuntimeError(f"background refine worker exited with code {bg.returncode}")
            time.sleep(5)
        t = time.time()
        time.sleep(60)
        out["bg_refine_passages_per_s_alone"] = bg_rate(t)
        t = time.time()
        for key, (ids, att, e) in inputs.items():
            pre, gen = measure(lm, tok, ids, att, emb=e)
            out["with_bg_refine"][key] = {"prefill_s": pre, "e2e_s": gen}
            print("with_bg", key, out["with_bg_refine"][key], flush=True)
        time.sleep(15)
        out["bg_refine_passages_per_s_during_queries"] = bg_rate(t)
    finally:
        bg.kill()
    print(out["bg_refine_passages_per_s_alone"], out["bg_refine_passages_per_s_during_queries"])
    json.dump(out, open("results/interference.json", "w"), indent=1)


if __name__ == "__main__":
    main()
