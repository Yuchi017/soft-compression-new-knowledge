"""PISCO + per-passage refinement + QA finetuning of the decoder (the qa_C / qa_R comparison, on PISCO).

PISCO (naver/pisco-mistral) was trained with sequence-level distillation only (Mistral-7B teacher answers, no
reconstruction). Here, with OUR single-passage setup (pisco_qca: one gold-containing passage per question):
  teacher : Mistral-7B-Instruct (all adapters off) reads the raw passage in PISCO's prompt -> teacher answer
            (PISCO's own recipe; its released mistral_label was generated from 5 docs, so it would not match).
  refine  : store, per passage, the compressor output (mem0) and the refined vectors (mem): Adam on PISCO's
            decoder reconstructing the passage, everything frozen (as scripts/pisco_refine_eval.py).
  train   : finetune only PISCO's decoder LoRA on the teacher answers, reading --vec mem0 (control) or mem (refined);
            the compressor is never run (vectors come from refine), the encoder LoRA is untouched.
  eval    : QA (match / F1 vs gold) for decoders {pisco, finetuned ckpts} x vectors {mem0, mem}, the raw-text
            upper bound (Mistral reads the passage), and reconstruction from mem0 / mem with PISCO's decoder.

Rows are picked as scripts/train.py does (shuffle with --seed, keep the first --n); --n 0 = whole file in order.
pisco_qca_* are PISCO's own training questions: train / val only. Test: nq.jsonl (NQ dev), triviaqa_test.jsonl.

usage (ragc env): see scripts/pipeline_pisco_qa.sh
"""
import argparse
import glob
import json
import os
import random
import sys
import time
from collections import defaultdict

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.recon_metrics import entity_hits, recall, token_f1
from src.metrics import exact_match, match
from src.models import load_model

INSTRUCTION = "Repeat the background document word for word."


def load_rows(path, n=0, seed=0):
    """Same selection as scripts/train.py:load_rows."""
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    if n and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    for r in rows:
        r["doc"] = r["context"] if "context" in r else r["passage"]
    return rows


class Pisco:
    def __init__(self):
        self.m = load_model("pisco")
        for p in self.m.parameters():
            p.requires_grad_(False)
        self.m.generation_top_k = 1
        self.tok, self.dec = self.m.decoder_tokenizer, self.m.decoder
        self.mem_ids = self.tok.mem_token_ids_pt.cuda()
        self.emb = self.dec.get_input_embeddings()
        self.slot = "".join(self.tok.mem_tokens) + self.tok.sep_token
        self.use_decoder()
        self.pisco_lora = self.lora_state()  # PISCO's own decoder adapter, to restore after loading a finetuned one

    def use_decoder(self):
        self.dec.set_adapter("decoder_adapter")

    def lora_params(self):
        return {n: p for n, p in self.dec.named_parameters() if "lora" in n and "decoder_adapter" in n}

    def lora_state(self):
        return {n: p.detach().clone() for n, p in self.lora_params().items()}

    def load_lora(self, state):
        params = self.lora_params()
        assert set(state) == set(params)
        with torch.no_grad():
            for n, p in params.items():
                p.copy_(state[n].to(p.dtype))

    def prompt(self, q):
        return self.m.blend_prompt_and_memory_tokens(q)

    def embed(self, ids, mem):
        x = self.emb(ids)
        return x.masked_scatter(torch.isin(ids, self.mem_ids).unsqueeze(-1), mem.to(x.dtype).reshape(-1, x.size(-1)))

    def batch(self, prompts, targets, max_target):
        """Right-padded teacher forcing: prompt + target + </s>, loss on the target."""
        seqs, labs = [], []
        for p, t in zip(prompts, targets):
            pi = self.tok(p, add_special_tokens=False)["input_ids"]
            ti = self.tok(t, add_special_tokens=False)["input_ids"][:max_target] + [self.tok.eos_token_id]
            seqs.append(pi + ti)
            labs.append([-100] * len(pi) + ti)
        L = max(map(len, seqs))
        ids = torch.tensor([s + [self.tok.pad_token_id] * (L - len(s)) for s in seqs]).cuda()
        mask = torch.tensor([[1] * len(s) + [0] * (L - len(s)) for s in seqs]).cuda()
        labels = torch.tensor([l + [-100] * (L - len(l)) for l in labs]).cuda()
        return ids, mask, labels

    def loss(self, ids, mask, labels, mem):
        return self.dec(inputs_embeds=self.embed(ids, mem), attention_mask=mask, labels=labels).loss

    @torch.no_grad()
    def generate(self, questions, mem, max_new_tokens):
        self.use_decoder()
        out = self.m.generate_from_compressed_documents_and_questions(
            questions=questions, compressed_documents=mem.cuda().to(torch.bfloat16), max_new_tokens=max_new_tokens)
        return [s.strip() for s in out]

    @torch.no_grad()
    def generate_text(self, rows, max_new_tokens):
        """Base Mistral (all adapters off) reads the raw passage in PISCO's prompt."""
        prompts = [self.prompt(r["question"]).replace(self.slot, r["doc"]) for r in rows]
        enc = self.tok(prompts, return_tensors="pt", padding="longest", add_special_tokens=False).to("cuda")
        self.dec.disable_adapters()  # transformers-native PEFT integration
        try:
            out = self.dec.generate(**enc, generation_config=self.m.generation_config, max_new_tokens=max_new_tokens)
        finally:
            self.dec.enable_adapters()
            self.use_decoder()
        return [s.strip() for s in self.tok.batch_decode(out[:, enc["input_ids"].size(1):], skip_special_tokens=True)]


def load_vecs(mem_dir, key):
    store = {}
    for path in sorted(glob.glob(os.path.join(mem_dir, "shard_*.pt"))):
        shard = torch.load(path)
        store.update(zip(shard["ids"], shard[key]))
    return store


def cmd_teacher(args):
    rows = load_rows(args.data, args.n, args.seed)
    P = Pisco()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    t0 = time.time()
    with open(args.out + ".tmp", "w") as f:
        for i in range(0, len(rows), args.batch_size):
            chunk = rows[i:i + args.batch_size]
            for r, a in zip(chunk, P.generate_text(chunk, args.max_new_tokens)):
                f.write(json.dumps({"id": r["id"], "teacher": a}, ensure_ascii=False) + "\n")
            if i // args.batch_size % 20 == 0:
                print(f"teacher {i + len(chunk)}/{len(rows)}  {time.time() - t0:.0f}s", flush=True)
    os.replace(args.out + ".tmp", args.out)


def cmd_refine(args):
    rows = load_rows(args.data, args.n, args.seed)
    P = Pisco()
    prompt = P.prompt(INSTRUCTION)
    os.makedirs(args.out, exist_ok=True)
    t0, done = time.time(), 0
    for s in range(0, len(rows), args.shard_size):
        path = os.path.join(args.out, f"shard_{s // args.shard_size:05d}.pt")
        if os.path.exists(path):
            continue
        chunk, m0s, ms, losses = rows[s:s + args.shard_size], [], [], []
        for i in range(0, len(chunk), args.batch_size):
            docs = [r["doc"] for r in chunk[i:i + args.batch_size]]
            with torch.no_grad():
                mem0 = P.m.compress_documents(docs).float()
            P.use_decoder()  # compress_documents switches to the encoder adapter
            ids, mask, labels = P.batch([prompt] * len(docs), docs, args.max_target)
            mem = mem0.clone().requires_grad_(True)
            opt = torch.optim.Adam([mem], lr=args.lr)
            loss = None
            for _ in range(args.steps):
                loss = P.loss(ids, mask, labels, mem)
                opt.zero_grad()
                loss.backward()
                opt.step()
            m0s.append(mem0.to(torch.bfloat16).cpu())
            ms.append(mem.detach().to(torch.bfloat16).cpu())
            losses.append(loss.item() if loss is not None else None)
        torch.save({"ids": [r["id"] for r in chunk], "mem0": torch.cat(m0s), "mem": torch.cat(ms), "loss": losses}, path + ".tmp")
        os.replace(path + ".tmp", path)
        done += len(chunk)
        rate = (time.time() - t0) / done
        print(f"{s + len(chunk)}/{len(rows)}  {rate:.2f} s/passage  last loss {losses[-1]:.4f}  "
              f"eta {rate * (len(rows) - s - len(chunk)) / 60:.0f} min", flush=True)
    with open(os.path.join(args.out, "meta.json"), "w") as f:
        json.dump({**vars(args), "n_rows": len(rows)}, f, indent=2)


def cmd_train(args):
    rows = load_rows(args.data, args.n, args.seed)
    val = load_rows(args.val_data, args.val_n, args.seed)
    teach = {}
    for p in (args.teacher, args.val_teacher):
        with open(p) as f:
            teach.update((r["id"], r["teacher"]) for r in map(json.loads, f))
    vecs = {**load_vecs(args.mem_dir, args.vec), **load_vecs(args.val_mem_dir, args.vec)}
    assert not {r["id"] for r in rows} & {r["id"] for r in val}
    assert all(r["id"] in vecs and r["id"] in teach for r in rows + val)

    P = Pisco()
    params = P.lora_params()
    for p in params.values():
        p.data = p.data.float()
        p.requires_grad_(True)
    P.dec.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    P.dec.config.use_cache = False
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, (args.max_steps - s) / args.max_steps))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log = open(os.path.join(args.out, "train_log.tsv"), "w")
    log.write("step\tloss\tval_loss\tval_match\tlr\n")

    def step_batch(chunk):
        ids, mask, labels = P.batch([P.prompt(r["question"]) for r in chunk], [teach[r["id"]] for r in chunk], args.max_target)
        mem = torch.stack([vecs[r["id"]] for r in chunk]).cuda()
        return P.loss(ids, mask, labels, mem)

    def evaluate():
        with torch.no_grad():
            vl = [step_batch(val[i:i + args.micro_batch]).item() for i in range(0, len(val), args.micro_batch)]
        sub, preds = val[:args.val_gen], []
        for i in range(0, len(sub), args.micro_batch):
            chunk = sub[i:i + args.micro_batch]
            preds += P.generate([r["question"] for r in chunk], torch.stack([vecs[r["id"]] for r in chunk]), args.max_new_tokens)
        return sum(vl) / len(vl), sum(match(p, r["answers"]) for p, r in zip(preds, sub)) / len(sub)

    accum = args.batch_size // args.micro_batch
    order, pos, t0 = [], 0, time.time()
    vl, vm = evaluate()
    log.write(f"0\t\t{vl:.4f}\t{vm:.4f}\t\n")
    print(f"step 0: val loss {vl:.4f}  val match {vm:.3f}", flush=True)
    for step in range(1, args.max_steps + 1):
        P.dec.train()
        tot = 0.0
        for _ in range(accum):
            if pos + args.micro_batch > len(order):
                order, pos = random.Random(args.seed + step).sample(rows, len(rows)), 0
            loss = step_batch(order[pos:pos + args.micro_batch]) / accum
            pos += args.micro_batch
            loss.backward()
            tot += loss.item()
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        P.dec.eval()
        line = f"{step}\t{tot:.4f}"
        if step % args.eval_steps == 0 or step == args.max_steps:
            vl, vm = evaluate()
            torch.save({n: p.detach().to(torch.bfloat16).cpu() for n, p in params.items()},
                       os.path.join(args.out, f"lora_step{step}.pt"))
            line += f"\t{vl:.4f}\t{vm:.4f}"
            print(f"step {step}: loss {tot:.4f}  val loss {vl:.4f}  val match {vm:.3f}  {time.time() - t0:.0f}s", flush=True)
        else:
            line += "\t\t"
        log.write(line + f"\t{sched.get_last_lr()[0]:.2e}\n")
        log.flush()
    os.replace(os.path.join(args.out, f"lora_step{args.max_steps}.pt"), os.path.join(args.out, "lora_final.pt"))


def cmd_train_full(args):
    """Continued training of PISCO itself: both LoRA adapters (compressor = encoder_adapter, reader =
    decoder_adapter) on teacher answers, the compressor run on the fly. Each step: --batch_size rows, half from --data
    (new kind) and half from --mix_data (PISCO's own training questions), as the branch runs of our models.
    No gradient checkpointing: PEFT switches adapters between the compressor and the reader pass, and a checkpointed
    recompute in backward would run with the wrong adapter. Saves both adapters at --save_steps: <out>/step-N/lora.pt."""
    new = load_rows(args.data, args.n, args.seed)
    old = load_rows(args.mix_data, args.mix_n, args.seed)
    teach = {}
    for p in args.teacher:
        with open(p) as f:
            teach.update((r["id"], r["teacher"]) for r in map(json.loads, f))
    assert not {r["id"] for r in new} & {r["id"] for r in old}
    missing = [r["id"] for r in new + old if r["id"] not in teach]
    assert not missing, f"{len(missing)} rows without teacher answers, e.g. {missing[:3]}"

    P = Pisco()
    params = {n: p for n, p in P.dec.named_parameters() if "lora" in n and ("encoder_adapter" in n or "decoder_adapter" in n)}
    assert any("encoder_adapter" in n for n in params) and any("decoder_adapter" in n for n in params)
    for p in params.values():
        p.data = p.data.float()

    def trainable():  # PEFT's set_adapter turns requires_grad off for the inactive adapter
        for p in params.values():
            p.requires_grad_(True)

    trainable()
    P.dec.config.use_cache = False
    opt = torch.optim.AdamW(params.values(), lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / args.warmup) * max(0.0, (args.max_steps - s) / args.max_steps))
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)
    log = open(os.path.join(args.out, "train_log.tsv"), "a")
    log.write("step\tloss\tloss_new\tloss_mix\tlr\tsec\n")
    saves = {int(x) for x in args.save_steps.split(",") if x} | {args.max_steps}

    def micro_loss(chunk):
        docs = [r["doc"] for r in chunk]
        mem = P.m.compress_documents(docs)  # with grad; switches to encoder_adapter
        P.use_decoder()
        trainable()
        ids, mask, labels = P.batch([P.prompt(r["question"]) for r in chunk], [teach[r["id"]] for r in chunk], args.max_target)
        return P.loss(ids, mask, labels, mem)

    streams = {"new": [new, [], 0], "mix": [old, [], 0]}

    def take(key, k, step):
        rows, order, pos = streams[key]
        if pos + k > len(order):
            order, pos = random.Random(args.seed * 1000 + step + (key == "mix")).sample(rows, len(rows)), 0
        streams[key] = [rows, order, pos + k]
        return order[pos:pos + k]

    half, t0 = args.batch_size // 2, time.time()
    accum = half // args.micro_batch
    for step in range(1, args.max_steps + 1):
        P.dec.train()
        parts = {}
        for key in ("new", "mix"):
            rows = take(key, half, step)
            tot = 0.0
            for i in range(0, half, args.micro_batch):
                loss = micro_loss(rows[i:i + args.micro_batch]) / (2 * accum)
                loss.backward()
                tot += loss.item()
            parts[key] = 2 * tot
        torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        P.dec.eval()
        loss = (parts["new"] + parts["mix"]) / 2
        log.write(f"{step}\t{loss:.4f}\t{parts['new']:.4f}\t{parts['mix']:.4f}\t{sched.get_last_lr()[0]:.2e}\t{time.time() - t0:.0f}\n")
        log.flush()
        if step % 10 == 0 or step == 1:
            print(f"step {step}/{args.max_steps}  loss {loss:.4f} (new {parts['new']:.4f}, mix {parts['mix']:.4f})  "
                  f"{(time.time() - t0) / step:.1f}s/step  peak {torch.cuda.max_memory_allocated() / 2**30:.1f}GB", flush=True)
        if step in saves:
            d = os.path.join(args.out, "final" if step == args.max_steps else f"step-{step}")
            os.makedirs(d, exist_ok=True)
            torch.save({n: p.detach().to(torch.bfloat16).cpu() for n, p in params.items()}, os.path.join(d, "lora.pt.tmp"))
            os.replace(os.path.join(d, "lora.pt.tmp"), os.path.join(d, "lora.pt"))
            print(f"saved {d}", flush=True)


def cmd_eval(args):
    rows = load_rows(args.data, args.n, args.seed)
    vec = {k: load_vecs(args.mem_dir, k) for k in ("mem0", "mem")}
    assert all(r["id"] in vec["mem"] for r in rows)
    P = Pisco()
    out_dir = os.path.join(ROOT, "results", "pisco_qa", args.name)
    os.makedirs(out_dir, exist_ok=True)
    mean = lambda xs: sum(xs) / len(xs)

    def run(tag, fn, max_new_tokens, recon=False):
        path = os.path.join(out_dir, f"{tag}.jsonl")
        if os.path.exists(path):
            print(f"{tag}: exists, skipped")
            return
        preds = []
        for i in range(0, len(rows), args.batch_size):
            preds += fn(rows[i:i + args.batch_size], max_new_tokens)
        recs, summ = [], defaultdict(list)
        hits = entity_hits([r["doc"] for r in rows], preds) if recon else [None] * len(rows)
        for r, p, h in zip(rows, preds, hits):
            if recon:
                m = {"token_f1": token_f1(p, r["doc"]), "entity_recall": recall(h),
                     "answer_kept": float(match(p, r["answers"])), "exact": float(p == r["doc"].strip())}
            else:
                m = {"match": float(match(p, r["answers"])), "exact": float(exact_match(p, r["answers"])),
                     "f1": max(token_f1(p, a) for a in r["answers"]), "words": len(p.split())}
            for k, v in m.items():
                if v is not None:
                    summ[k].append(v)
            recs.append({"id": r["id"], "question": r["question"], "answers": r["answers"], "pred": p, **m})
        with open(path, "w") as f:
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in recs)
        s = {k: mean(v) for k, v in summ.items()}
        with open(os.path.join(out_dir, f"{tag}.summary.json"), "w") as f:
            json.dump({"tag": tag, "data": args.data, "n": len(rows), "metrics": s}, f, indent=2)
        print(f"{args.name} {tag}: " + "  ".join(f"{k}={v:.3f}" for k, v in s.items()), flush=True)

    gen = lambda key: (lambda chunk, k: P.generate([r["question"] for r in chunk], torch.stack([vec[key][r["id"]] for r in chunk]), k))
    run("text_qa", lambda chunk, k: P.generate_text(chunk, k), args.max_new_tokens)
    for key in ("mem0", "mem"):
        run(f"recon_pisco_{key}", lambda chunk, k, key=key: P.generate([INSTRUCTION] * len(chunk),
                                                                     torch.stack([vec[key][r["id"]] for r in chunk]), k),
            220, recon=True)
    decoders = [("pisco", None)] + [(os.path.basename(os.path.dirname(c)), c) for c in args.lora]
    for name, ckpt in decoders:
        P.load_lora(P.pisco_lora if ckpt is None else torch.load(ckpt))
        for key in ("mem0", "mem"):
            run(f"qa_{name}_{key}", gen(key), args.max_new_tokens)
    P.load_lora(P.pisco_lora)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--data", required=True)
    common.add_argument("--n", type=int, default=0)
    common.add_argument("--seed", type=int, default=0)
    common.add_argument("--batch_size", type=int, default=16)
    common.add_argument("--max_new_tokens", type=int, default=64)

    a = sub.add_parser("teacher", parents=[common])
    a.add_argument("--out", required=True)
    a.set_defaults(max_new_tokens=128)
    a = sub.add_parser("refine", parents=[common])
    a.add_argument("--out", required=True)
    a.add_argument("--steps", type=int, default=30)
    a.add_argument("--lr", type=float, default=1e-1)
    a.add_argument("--max_target", type=int, default=192)
    a.add_argument("--shard_size", type=int, default=1024)
    a = sub.add_parser("train", parents=[common])
    a.add_argument("--teacher", required=True)
    a.add_argument("--val_data", required=True)
    a.add_argument("--val_n", type=int, default=500)
    a.add_argument("--val_teacher", required=True)
    a.add_argument("--val_gen", type=int, default=200)
    a.add_argument("--mem_dir", required=True)
    a.add_argument("--val_mem_dir", required=True)
    a.add_argument("--vec", choices=["mem0", "mem"], required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--micro_batch", type=int, default=16)
    a.add_argument("--max_steps", type=int, default=200)
    a.add_argument("--warmup", type=int, default=10)
    a.add_argument("--eval_steps", type=int, default=50)
    a.add_argument("--max_target", type=int, default=128)
    a.set_defaults(batch_size=128)
    a = sub.add_parser("train_full", parents=[common])
    a.add_argument("--mix_data", required=True)
    a.add_argument("--mix_n", type=int, default=0)
    a.add_argument("--teacher", nargs="+", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--lr", type=float, default=1e-4)
    a.add_argument("--micro_batch", type=int, default=8)
    a.add_argument("--max_steps", type=int, default=475)
    a.add_argument("--warmup", type=int, default=10)
    a.add_argument("--save_steps", default="16,80,160,240,352")
    a.add_argument("--max_target", type=int, default=128)
    a.set_defaults(batch_size=128)
    a = sub.add_parser("eval", parents=[common])
    a.add_argument("--mem_dir", required=True)
    a.add_argument("--name", required=True)
    a.add_argument("--lora", nargs="*", default=[], help="finetuned decoder adapters (<dir>/lora_final.pt)")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    {"teacher": cmd_teacher, "refine": cmd_refine, "train": cmd_train, "train_full": cmd_train_full, "eval": cmd_eval}[args.cmd](args)


if __name__ == "__main__":
    main()
