"""Accuracy-cost trade-off, cost side (2026-11-11). PISCO-like Qwen3.5-4B models with 4 / 8 / 24 vectors per passage
and the uncompressed generator reading the raw passage. On one L40S, after warm-up, with cuda synchronisation:
  index time  : compressor forward per passage; one refinement step per passage (original generator's reconstruction
                loss, forward + backward, as in refine_dump.py); batch 16
  query time  : reader latency per question (prefill + 16 generated tokens, min_new_tokens=16 so that every
                variant decodes the same length) with the top 1 or top 5 passages, batch 1 and batch 16
  storage     : bytes per passage (bf16 vectors; raw text in UTF-8, and its token count)
usage: CUDA_VISIBLE_DEVICES=1 python scripts/cost_tradeoff.py
out: results/cost_tradeoff.json
"""
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [ROOT, os.path.join(ROOT, "scripts")]
from src.compress.data import Collator, SYSTEM, TEMPLATE_KW
from src.compress.model import CompressRAG, MEM

M = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
CK = {4: f"{M}/qa_D_distill_mem4_from1400/final", 8: f"{M}/qa_D_distill_from1400/final",
      24: f"{M}/qa_D_distill_mem24_from1400/final"}
DATA = "data/processed/pisco_qca_test1000.jsonl"


def timed(fn, reps):
    for _ in range(2):
        fn()
    torch.cuda.synchronize()
    t = time.time()
    for _ in range(reps):
        fn()
    torch.cuda.synchronize()
    return (time.time() - t) / reps


def prompt_ids(tok, background, question):
    msgs = [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"Background:\n{background}\n\nQuestion: {question}"}]
    return tok.apply_chat_template(msgs, add_generation_prompt=True, **TEMPLATE_KW)


@torch.no_grad()
def gen_time(model, ids_list, mem=None, raw=False, reps=6):
    tok = model.tok
    n = max(map(len, ids_list))
    ids = torch.tensor([[tok.pad_token_id] * (n - len(x)) + x for x in ids_list]).cuda()
    att = (ids != tok.pad_token_id).long()
    kw = dict(max_new_tokens=16, min_new_tokens=16, do_sample=False, pad_token_id=tok.pad_token_id)
    if raw:
        def run():
            with model.model.disable_adapter():
                model.model.generate(input_ids=ids, attention_mask=att, **kw)
    else:
        model._use("decoder")
        emb = model.decoder_embeds(ids, mem)

        def run():
            model.model.generate(inputs_embeds=emb, attention_mask=att, **kw)
    return timed(run, reps) / len(ids_list)


def main():
    rows = [json.loads(l) for l in open(DATA)][:256]
    out = {"gpu": torch.cuda.get_device_name(0), "n_passages": len(rows)}
    raw_model = None
    for n_mem, ck in CK.items():
        model = CompressRAG.load(ck).cuda().eval()
        for p in model.parameters():
            p.requires_grad_(False)
        col = Collator(model, "recon")
        batches = [{k: v.cuda() for k, v in col(rows[i:i + 16]).items()} for i in range(0, 224, 16)]
        it = iter(range(10 ** 9))

        def comp():
            b = batches[next(it) % len(batches)]
            model.compress(b["comp_ids"], b["comp_mask"])

        def step():
            b = batches[next(it) % len(batches)]
            with torch.no_grad():
                z = model.compress(b["comp_ids"], b["comp_mask"]).float()
            z.requires_grad_(True)
            model._use("decoder")
            with model.model.disable_adapter():
                loss = model.model(inputs_embeds=model.decoder_embeds(b["dec_ids"], z.to(torch.bfloat16)),
                                   attention_mask=b["dec_mask"], labels=b["labels"]).loss
            loss.backward()

        with torch.no_grad():
            t_comp = timed(comp, 10) / 16
        t_step = timed(step, 10) / 16 - t_comp
        rec = {"compress_s_per_passage": t_comp, "refine_step_s_per_passage": t_step,
               "bytes_per_passage": n_mem * model.model.config.get_text_config().hidden_size * 2}
        for k in (1, 5):
            bg = "\n".join([MEM * n_mem] * k)
            for bs in (1, 16):
                qs = rows[:bs]
                ids_list = [prompt_ids(model.tok, bg, r["question"]) for r in qs]
                with torch.no_grad():
                    mem = model.compress(*[x.cuda() for x in (col(qs * k)["comp_ids"], col(qs * k)["comp_mask"])])
                mem = mem.view(k, bs, n_mem, -1).transpose(0, 1).reshape(bs, k * n_mem, -1)
                rec[f"query_s_top{k}_bs{bs}"] = gen_time(model, ids_list, mem=mem)
                rec[f"reader_input_tokens_top{k}"] = len(ids_list[0])
        out[f"mem{n_mem}"] = rec
        print(n_mem, rec, flush=True)
        if n_mem == 8:
            raw_model = model
        else:
            del model
            torch.cuda.empty_cache()
    # raw passage: the same backbone, adapters off, reading the text
    model, tok = raw_model, raw_model.tok
    rec = {"bytes_per_passage": sum(len(r["context"].encode()) for r in rows) / len(rows),
           "tokens_per_passage": sum(len(tok(r["context"], add_special_tokens=False).input_ids) for r in rows) / len(rows)}
    for k in (1, 5):
        for bs in (1, 16):
            qs = rows[:bs]
            others = rows[bs:bs + 4 * bs]
            ids_list = []
            for j, r in enumerate(qs):
                ctx = [r["context"]] + [others[(j * 4 + t) % len(others)]["context"] for t in range(k - 1)]
                ids_list.append(prompt_ids(tok, "\n".join(ctx), r["question"]))
            rec[f"query_s_top{k}_bs{bs}"] = gen_time(model, ids_list, raw=True)
            rec[f"reader_input_tokens_top{k}"] = sum(map(len, ids_list)) / len(ids_list)
    out["raw"] = rec
    print("raw", rec, flush=True)
    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/cost_tradeoff.json", "w"), indent=1)


if __name__ == "__main__":
    main()
