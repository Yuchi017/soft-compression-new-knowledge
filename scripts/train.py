"""Train CompressRAG variants.

stage recon (shared by D, B, C): compressor LoRA + <MEM> embedding + connector learn to reconstruct the
                                 context; decoder frozen (= original backbone). With --init it continues from
                                 a recon checkpoint (e.g. on another domain); output recon_cont_<train file>.
stage qa, --setup:
  raw : no compression, decoder LoRA reads the context as text           (upper bound)
  A   : PISCO-style, no recon stage: compressor + connector + decoder
  D   : recon -> PISCO-style:        compressor + connector + decoder    (--init <recon ckpt>)
  B   : recon -> ICAE-style:         compressor + connector, decoder frozen (--init <recon ckpt>)
  C   : recon -> ours:               decoder only, compressor + connector frozen (--init <recon ckpt>)

Same data, steps and hyper-parameters for every setup. Runs in the `ragtrain` env.
Outputs go to ckpt/<compressor model>_<generator model>/<recon | qa_SETUP> unless --out is given
(compressor and generator share the backbone here, e.g. ckpt/Qwen3.5-4B_Qwen3.5-4B/recon).
usage:
  python scripts/train.py --stage recon --backbone Qwen/Qwen3.5-4B
  python scripts/train.py --stage qa --setup C --init ckpt/Qwen3.5-4B_Qwen3.5-4B/recon/final
"""
import argparse
import json
import os
import random
import sys

import torch
from transformers import Trainer, TrainerCallback, TrainingArguments

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.compress.data import Collator
from src.compress.model import CompressRAG
from src.compress.recon_metrics import entity_hits, recall
from src.compress.recon_metrics import token_f1
from src.metrics import match

# setup -> (compress, train compressor side, train decoder side, starts from the recon checkpoint)
SETUPS = {
    "raw": (False, False, True, False),
    "A": (True, True, True, False),
    "D": (True, True, True, True),
    "B": (True, True, False, True),
    "C": (True, False, True, True),
}


def load_rows(path, n=None, seed=0):
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    if n and n < len(rows):
        random.Random(seed).shuffle(rows)
        rows = rows[:n]
    return rows


class GenerationCheck(TrainerCallback):
    """At every evaluation, generate on fixed val rows and save them to <out>/samples/step-N.jsonl.
    recon: score = token F1 between the rewrite and the context, plus entity recall (spaCy NER);
    qa: score = Match. Same metrics as scripts/recon_eval.py (src/compress/recon_metrics.py)."""

    def __init__(self, model, rows, task, out, loss_log=None, mem_store=None, multi_doc=False, k=None, tag=None):
        """k (pool or nested models): generate with k vectors per passage; samples go to samples_k<k>/, log column
        gen_score_k<k>. tag: a second check set (--gen_check_extra), samples_<tag>[_k<k>]/, column gen_score_<tag>[_k<k>]."""
        self.model, self.rows, self.task, self.loss_log, self.k, self.tag = model, rows, task, loss_log, k, tag
        self.collate = Collator(model, task, for_generation=True, mem_store=mem_store, multi_doc=multi_doc)
        if k:
            self.collate.n_mem = k
        self.name = "_".join(x for x in (tag, f"k{k}" if k else None) if x)
        self.dir = os.path.join(out, f"samples_{self.name}" if self.name else "samples")
        os.makedirs(self.dir, exist_ok=True)

    def on_evaluate(self, args, state, control, **kw):
        self.model.eval()
        preds = []
        for i in range(0, len(self.rows), 8):
            batch = {k: v.cuda() for k, v in self.collate(self.rows[i:i + 8]).items()}
            preds += self.model.generate(**batch, max_new_tokens=200 if self.task == "recon" else 32)
        self.model.train()
        ent = None
        if self.task == "recon":
            scores = [token_f1(p, r["context"]) for p, r in zip(preds, self.rows)]
            ent = recall([h for hs in entity_hits([r["context"] for r in self.rows], preds) for h in hs])
        else:
            scores = [float(match(p, r["answers"])) for p, r in zip(preds, self.rows)]
        with open(os.path.join(self.dir, f"step-{state.global_step}.jsonl"), "w") as f:
            for p, r, sc in zip(preds, self.rows, scores):
                f.write(json.dumps({"id": r["id"], "question": r.get("question"), "answers": r.get("answers"),
                                    "context": r["context"], "pred": p, "score": sc}, ensure_ascii=False) + "\n")
        if self.loss_log:
            extra = {"ent_recall": ent} if ent is not None else {}
            extra[f"gen_score_{self.name}" if self.name else "gen_score"] = sum(scores) / len(scores)
            self.loss_log.add(state.global_step, **extra)
        name = "recon token-F1" if self.task == "recon" else "QA Match"
        ent_txt = f"  entity recall: {ent:.3f}" if ent is not None else ""
        name += f" [{self.tag}]" if self.tag else ""
        name += f" k={self.k}" if self.k else ""
        print(f"[step {state.global_step}] {name} on {len(self.rows)} val rows: {sum(scores) / len(scores):.3f}{ent_txt}"
              f"  -> {self.dir}/step-{state.global_step}.jsonl", flush=True)


class LossLog(TrainerCallback):
    """Append every logged value (train loss, eval loss, lr, grad norm) to <out>/train_log.tsv as it happens."""

    COLS = ["step", "loss", "eval_loss", "gen_score", "ent_recall", "learning_rate", "grad_norm",
            "gen_score_k4", "gen_score_k8", "gen_score_k16", "gen_score_k24", "gen_score_k32",
            "gen_score_swap", "gen_score_swap_k8", "gen_score_swap_k24"]

    def __init__(self, out):
        os.makedirs(out, exist_ok=True)
        self.path = os.path.join(out, "train_log.tsv")
        with open(self.path, "w") as f:
            f.write("\t".join(self.COLS) + "\n")

    def add(self, step, **values):
        row = [str(step)] + [f"{values[c]:.6g}" if c in values else "" for c in self.COLS[1:]]
        with open(self.path, "a") as f:
            f.write("\t".join(row) + "\n")

    def on_log(self, args, state, control, logs=None, **kw):
        if logs and ("loss" in logs or "eval_loss" in logs):
            self.add(state.global_step, **{c: logs[c] for c in self.COLS[1:] if c in logs})


class StopAt(TrainerCallback):
    """Stop after a given number of steps while the LR schedule follows --max_steps (to replay a segment of
    an earlier run's schedule)."""

    def __init__(self, step):
        self.step = step

    def on_step_end(self, args, state, control, **kw):
        if self.step and state.global_step >= self.step:
            control.should_training_stop = True


class SaveEvery(TrainerCallback):
    def __init__(self, model, out, every):
        self.model, self.out, self.every = model, out, every

    def on_step_end(self, args, state, control, **kw):
        if self.every and state.global_step % self.every == 0:
            self.model.save(os.path.join(self.out, f"step-{state.global_step}"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["recon", "qa"])
    ap.add_argument("--setup", choices=list(SETUPS), help="qa stage only")
    ap.add_argument("--init", default=None, help="recon checkpoint (setups D, B, C)")
    ap.add_argument("--backbone", default="unsloth/Llama-3.1-8B-Instruct")
    ap.add_argument("--n_mem", type=int, default=8, help="<MEM> vectors per passage (new models only; --init keeps its own)")
    ap.add_argument("--train", default=os.path.join(ROOT, "data/processed/pisco_qca_train.jsonl"))
    ap.add_argument("--val", default=os.path.join(ROOT, "data/processed/pisco_qca_val.jsonl"))
    ap.add_argument("--n_train", type=int, default=None, help="subsample the training set")
    ap.add_argument("--n_val", type=int, default=500)
    ap.add_argument("--out", default=None, help="default: ckpt/<compressor>_<generator>/<recon | qa_SETUP>")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max_steps", type=int, default=-1)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--grad_accum", type=int, default=16)
    ap.add_argument("--save_steps", type=int, default=0)
    ap.add_argument("--eval_steps", type=int, default=130, help="~30 min at batch 8 x accum 16 on one L40S")
    ap.add_argument("--warmup", type=float, default=0.05, help="warmup steps (float = ratio of total steps)")
    ap.add_argument("--stop_at", type=int, default=None, help="stop after this many steps (schedule uses --max_steps)")
    ap.add_argument("--n_key_mem", type=int, default=0,
                    help="recon: reserve the last k <MEM> vectors for the passage's digit strings (+ auxiliary loss)")
    ap.add_argument("--entity_weight", type=float, default=1.0,
                    help="recon: loss weight of tokens inside named entities (spaCy), 1 = plain mean")
    ap.add_argument("--mem_dir", default=None,
                    help="qa: read precomputed (refined) vectors from <mem_dir>/{train,val} (scripts/refine_dump.py) "
                         "instead of running the compressor")
    ap.add_argument("--answers", default=None,
                    help="qa: jsonl of {id, target} (scripts/qa_teacher.py) -> train on these answers (distillation) "
                         "instead of the gold answer; must cover every train and val row")
    ap.add_argument("--recon_train", choices=["compressor", "decoder", "both"], default="compressor",
                    help="recon stage: which side learns (default: compressor + connector, generator frozen)")
    ap.add_argument("--recon_weight", type=float, default=0.0,
                    help="qa: + this x the loss of rewriting the passage from the same vectors (keeps the decoder able "
                         "to reconstruct), 0 = plain QA training")
    ap.add_argument("--multi_doc", action="store_true",
                    help="qa: rows with \"contexts\" are read whole (k passages, each compressed on its own; src.compress.data.Collator)")
    ap.add_argument("--pool", action="store_true",
                    help="new models only: mean-pooling compressor (src/compress/model.py, pool=True) instead of <MEM> tokens")
    ap.add_argument("--pool_ks", default=None,
                    help="pool models: comma-separated numbers of vectors per passage, one drawn per batch (e.g. 4,8,16,24,32)")
    ap.add_argument("--bidir", nargs="?", const="full", default=False, choices=["full", "prefix"],
                    help="new models only: non-causal compressor attention; full (default when given) or prefix "
                         "(passage bidirectional, <MEM> sees everything; CompressRAG docstring)")
    ap.add_argument("--gen_check_n", type=int, default=32, help="val rows generated at every evaluation")
    ap.add_argument("--gen_check_ks", default=None,
                    help="pool or nested models: comma-separated k values for the generation check (nested: first k vectors)")
    ap.add_argument("--gen_check_extra", default=None,
                    help="PATH:N:TAG - also generate on the last N rows of PATH at every evaluation (e.g. substituted "
                         "passages, to see whether the reader reads the vectors or answers from memory); column gen_score_<TAG>")
    ap.add_argument("--nested_weights", default=None,
                    help="nested training: comma-separated loss weights, one per k of --nested_ks in increasing k order "
                         "(normalized to sum 1); default: token mean over all rows")
    ap.add_argument("--nested_ks", default=None,
                    help="causal <MEM> models: comma-separated prefix sizes, e.g. 4,8,12,16,20,24 (max = n_mem); every passage "
                         "is compressed once and the loss is the mean over k of the loss with its first k vectors (Matryoshka)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_seed", type=int, default=None,
                    help="seed of the train / val subsample (default: --seed); fix it to vary only init and data order")
    args = ap.parse_args()

    if args.stage == "recon":  # --init optional: continue reconstruction training
        compress = True
        train_c, train_d = {"compressor": (True, False), "decoder": (False, True), "both": (True, True)}[args.recon_train]
    else:
        assert args.setup, "--setup is required for the qa stage"
        compress, train_c, train_d, needs_init = SETUPS[args.setup]
        assert bool(args.init) == needs_init, f"--init is {'required' if needs_init else 'not used'} here"

    key = dict(n_key_mem=args.n_key_mem) if args.n_key_mem else {}
    model = (CompressRAG.load(args.init, **key) if args.init
             else CompressRAG(args.backbone, compress=compress, n_mem=args.n_mem, pool=args.pool, bidir=args.bidir, **key))
    pool_ks = [int(k) for k in args.pool_ks.split(",")] if args.pool_ks else None
    assert not pool_ks or model.pool
    nested_ks = [int(k) for k in args.nested_ks.split(",")] if args.nested_ks else None
    assert not (nested_ks and pool_ks)
    if args.nested_weights:
        w = [float(x) for x in args.nested_weights.split(",")]
        assert nested_ks and len(w) == len(nested_ks)
        model.nest_weights = {k: x / sum(w) for k, x in zip(sorted(nested_ks), w)}
        print(f"nested loss weights: {model.nest_weights}")
    if args.out is None:
        name = model.cfg["backbone"].split("/")[-1]
        if args.stage == "qa":
            tag = f"qa_{args.setup}"
        else:
            data = os.path.basename(args.train).split(".")[0].replace("_train", "")
            tag = f"recon_cont_{data}" if args.init else "recon" if args.n_mem == 8 else f"recon_mem{args.n_mem}"
        args.out = os.path.join(ROOT, "ckpt", f"{name}_{name}", tag)
    if args.recon_weight:
        assert args.stage == "qa" and model.compress_ctx and not model.n_key_mem
        model.recon_weight = args.recon_weight
    model.set_trainable(compressor=train_c, decoder=train_d)
    model.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.cuda()
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"stage={args.stage} setup={args.setup} compress={compress} train compressor={train_c} decoder={train_d} "
          f"trainable params={n_train / 1e6:.1f}M")

    task = "recon" if args.stage == "recon" else "qa"
    data_seed = args.seed if args.data_seed is None else args.data_seed
    val_rows = load_rows(args.val, args.n_val, data_seed)
    train_rows = load_rows(args.train, args.n_train, data_seed)
    if args.answers:
        assert args.stage == "qa"
        with open(args.answers) as f:
            targets = {r["id"]: r["target"] for r in map(json.loads, f)}
        for r in train_rows + val_rows:
            r["target"] = targets[r["id"]]
        print(f"distillation targets from {args.answers} ({len(targets)} answers)")
    mem_store = None
    if args.mem_dir:  # one store for train + val rows: the Trainer uses the same collator for both
        assert args.stage == "qa" and not train_c, "precomputed vectors only make sense with a frozen compressor"
        from refine_dump import load_mem
        train_mem, val_mem = (load_mem(os.path.join(args.mem_dir, s)) for s in ("train", "val"))
        assert not train_mem.keys() & val_mem.keys()
        mem_store = {**train_mem, **val_mem}
        print(f"precomputed vectors: {len(train_mem)} train, {len(val_mem)} val from {args.mem_dir}")
    loss_log = LossLog(args.out)
    extra_checks = []
    if args.gen_check_extra:
        import ast
        path, n, tag = args.gen_check_extra.split(":")
        with open(path) as f:
            rows = [json.loads(l) for l in f][-int(n):]
        for r in rows:  # some files store the alias list as its Python repr
            if isinstance(r["answers"], str):
                r["answers"] = ast.literal_eval(r["answers"])
        extra_checks = [GenerationCheck(model, rows, task, args.out, loss_log, mem_store, args.multi_doc, k, tag)
                        for k in ([int(x) for x in args.gen_check_ks.split(",")] if args.gen_check_ks else [None])]
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir=args.out, num_train_epochs=args.epochs, max_steps=args.max_steps,
            per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
            gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, warmup_steps=args.warmup,
            weight_decay=0.1, max_grad_norm=1.0, bf16=True, logging_steps=10, eval_strategy="steps",
            eval_steps=args.eval_steps, eval_on_start=True, save_strategy="no", report_to="tensorboard", remove_unused_columns=False,
            dataloader_num_workers=2, seed=args.seed),
        train_dataset=train_rows,
        eval_dataset=val_rows,
        data_collator=Collator(model, task, entity_weight=args.entity_weight, mem_store=mem_store, multi_doc=args.multi_doc, ks=pool_ks,
                               recon_aux=args.recon_weight > 0, nested_ks=nested_ks),
        callbacks=[SaveEvery(model, args.out, args.save_steps), loss_log,
                   *[GenerationCheck(model, val_rows[:args.gen_check_n], task, args.out, loss_log, mem_store, args.multi_doc, k)
                     for k in ([int(x) for x in args.gen_check_ks.split(",")] if args.gen_check_ks else [None])],
                   *extra_checks,
                   StopAt(args.stop_at)],
    )
    trainer.train()
    print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    model.save(os.path.join(args.out, "final"))
    with open(os.path.join(args.out, "final", "train_args.json"), "w") as f:
        json.dump(vars(args), f, indent=2)


if __name__ == "__main__":
    main()
