"""Query-time latency, compressed vs raw passage, with the reader's LoRA merged into the weights (2026-11-12), so that
both sides run the same dense Qwen3.5-4B. Refinement does not change query time (same number of vectors), so one
compressed measurement covers refined and unrefined vectors.
  prefill : one forward pass over the whole input (time to first token)
  e2e     : generate 16 tokens (min_new_tokens=16), prefill included
top-k in {1, 5, 20} passages per question, batch 1 and 16; Wiki test questions and passages; one L40S, warm-up,
cuda synchronisation. The compressed vectors are computed beforehand (index time) and not timed.
usage: CUDA_VISIBLE_DEVICES=1 python scripts/latency_merged.py
out: results/latency_merged.json
"""
import json
import os
import sys
import time

import torch
from transformers import AutoModelForCausalLM

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from src.compress.data import Collator, SYSTEM, TEMPLATE_KW
from src.compress.model import CompressRAG, MEM

M = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
CK = {4: f"{M}/qa_D_distill_mem4_from1400/final", 8: f"{M}/qa_D_distill_from1400/final",
      24: f"{M}/qa_D_distill_mem24_from1400/final"}
KS, BSS, REPS = (1, 5, 20), (1, 16), 5


def timed(fn):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(REPS):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / REPS


def prompt(tok, background, q):
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": f"Background:\n{background}\n\nQuestion: {q}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, **TEMPLATE_KW)


def left_pad(tok, seqs):
    n = max(map(len, seqs))
    ids = torch.tensor([[tok.pad_token_id] * (n - len(s)) + s for s in seqs]).cuda()
    return ids, (ids != tok.pad_token_id).long()


@torch.no_grad()
def measure(lm, tok, ids, att, emb=None):
    kw = dict(attention_mask=att)
    inp = dict(inputs_embeds=emb) if emb is not None else dict(input_ids=ids)
    pre = timed(lambda: lm(**inp, **kw, use_cache=True, logits_to_keep=1))
    gen = timed(lambda: lm.generate(**inp, **kw, max_new_tokens=16, min_new_tokens=16, do_sample=False,
                                    pad_token_id=tok.pad_token_id))
    return pre, gen


def main():
    rows = [json.loads(l) for l in open("data/processed/pisco_qca_test1000.jsonl")][:16 * 20 + 16]
    qs, pool = rows[:16], rows[16:]
    out = {"gpu": torch.cuda.get_device_name(0), "reps": REPS, "note": "seconds per batch; reader LoRA merged"}
    tok = None
    for n_mem, ck in CK.items():
        model = CompressRAG.load(ck).cuda().eval()
        tok = model.tok
        col = Collator(model, "recon")
        # index time (not timed here): vectors for every passage used below
        with torch.no_grad():
            ctx = [{"context": r["context"], "question": "", "answers": [""]} for r in pool]
            mem = torch.cat([model.compress(*[x.cuda() for x in (b["comp_ids"], b["comp_mask"])])
                             for b in (col(ctx[i:i + 16]) for i in range(0, len(ctx), 16))])
        model.model.delete_adapter("compressor")
        model.model.set_adapter("decoder")
        lm = model.model.merge_and_unload().eval()
        emb_layer = lm.get_input_embeddings()
        mem_id = tok.convert_tokens_to_ids(MEM)
        rec = {}
        for k in KS:
            for bs in BSS:
                seqs, vecs = [], []
                for j in range(bs):
                    seqs.append(prompt(tok, "\n".join([MEM * n_mem] * k), qs[j]["question"]))
                    vecs.append(mem[(j * k + torch.arange(k)) % len(mem)].reshape(k * n_mem, -1))
                ids, att = left_pad(tok, seqs)
                e = emb_layer(ids).masked_scatter((ids == mem_id).unsqueeze(-1), torch.stack(vecs).to(torch.bfloat16))
                pre, gen = measure(lm, tok, ids, att, emb=e)
                rec[f"top{k}_bs{bs}"] = {"prefill_s": pre, "e2e_s": gen, "input_tokens": int(att.sum(1).float().mean())}
                print(n_mem, k, bs, rec[f"top{k}_bs{bs}"], flush=True)
                out[f"mem{n_mem}"] = rec; json.dump(out, open("results/latency_merged.json", "w"), indent=1)
        out[f"mem{n_mem}"] = rec
        del model, lm, mem
        torch.cuda.empty_cache()
    lm = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-4B", dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
    rec = {}
    for k in KS:
        for bs in BSS:
            seqs = [prompt(tok, "\n".join(pool[(j * k + t) % len(pool)]["context"] for t in range(k)), qs[j]["question"])
                    for j in range(bs)]
            ids, att = left_pad(tok, seqs)
            pre, gen = measure(lm, tok, ids, att)
            rec[f"top{k}_bs{bs}"] = {"prefill_s": pre, "e2e_s": gen, "input_tokens": int(att.sum(1).float().mean())}
            print("raw", k, bs, rec[f"top{k}_bs{bs}"], flush=True)
            out["raw"] = rec; json.dump(out, open("results/latency_merged.json", "w"), indent=1)
    out["raw"] = rec
    json.dump(out, open("results/latency_merged.json", "w"), indent=1)


if __name__ == "__main__":
    main()
