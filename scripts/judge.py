"""LLM fallback for answers the string match marked wrong.

Only predictions with match == False are sent to the LLM, with the question, the gold answer(s), the
document the method was given, and the raw answer. The LLM returns one of:
  correct   : the answer actually gives the gold answer
  wrong     : the answer is really wrong
  truncated : the answer is cut off before it gives an answer
Final accuracy = string match OR judge 'correct'.

Runs in the `my_spec` env (vLLM; no pandas there, so this file only reads jsonl).
usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/judge.py --data nq --method pisco
reads: results/<data>/<method>.jsonl     writes: results/<data>/<method>.judged.jsonl
nq_swap: judges org_acc (gold = original answer, original context) and sub_acc (gold = substituted answer,
substituted context) separately; closed_book is judged without a document.
"""
import argparse
import json
import os
import sys

# vLLM's FlashInfer JIT shells out to `ninja`, which lives in this env's bin/ (not on PATH unless activated)
os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
LABELS = ["correct", "wrong", "truncated"]

PROMPT = """You are checking the answer of a question-answering system against the gold answer.

Question: {question}
{doc_block}Gold answer(s): {gold}

System answer:
\"\"\"{pred}\"\"\"

Classify the system answer:
- correct: it gives the gold answer (same meaning; wording may differ)
- wrong: it gives a different answer, or no answer
- truncated: it is cut off before it gives an answer
If the text is cut off but the answer was already given before the cut, judge that answer (correct or wrong);
use truncated only when no answer has been given yet.

Judge against the gold answer, not your own knowledge.
Reply with exactly one word: correct, wrong, or truncated."""


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def build_items(data, method):
    """(row index, field, question, gold, doc, pred) for every prediction the string match marked wrong."""
    rows = jsonl(os.path.join(ROOT, "results", data, f"{method}.jsonl"))
    items = []
    if data == "nq":
        docs = {x["id"]: x["passage"] for x in jsonl(os.path.join(ROOT, "data", "processed", "nq.jsonl"))}
        for i, r in enumerate(rows):
            if not r["match"]:
                doc = None if method == "closed_book" else docs[r["id"]]
                items.append((i, "match", r["question"], r["answers"], doc, r["pred"]))
    else:
        src = {x["id"]: x for x in jsonl(os.path.join(ROOT, "data", "processed", "nq_swap.jsonl"))}
        for i, r in enumerate(rows):
            if method == "closed_book":
                if not r["known"]:
                    items.append((i, "known", r["question"], r["org_answers"], None, r["pred"]))
                continue
            if not r["org_acc"]:
                items.append((i, "org_acc", r["question"], r["org_answers"], src[r["id"]]["org_context"], r["org_pred"]))
            if not r["sub_acc"]:
                items.append((i, "sub_acc", r["question"], r["sub_answers"], src[r["id"]]["sub_context"], r["sub_pred"]))
    return rows, items


def make_prompts(tok, items):
    """items: iterable of (question, gold list, doc or None, pred) -> chat-formatted prompts."""
    prompts = []
    for q, gold, doc, pred in items:
        doc_block = f"Document given to the system:\n\"\"\"{doc}\"\"\"\n" if doc else ""
        content = PROMPT.format(question=q, doc_block=doc_block, gold=" / ".join(gold), pred=pred)
        prompts.append(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False))
    return prompts


def load_llm(model):
    from vllm import LLM, SamplingParams
    kwargs = dict(gpu_memory_utilization=0.92, max_model_len=4096, enable_prefix_caching=True)
    if "Qwen3.6" in model or "Qwen3.5" in model:  # multimodal checkpoints: text only
        kwargs["limit_mm_per_prompt"] = {"image": 0, "video": 0}
        kwargs["max_num_seqs"] = 128  # hybrid Mamba layers: one cache block per sequence
    llm = LLM(model, **kwargs)
    return llm, SamplingParams(temperature=0.0, max_tokens=8)


def parse(text):
    w = text.strip().lower().split()
    return w[0].strip(".,:") if w and w[0].strip(".,:") in LABELS else "parse_error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, choices=["nq", "nq_swap"])
    ap.add_argument("--method", required=True)
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    rows, items = build_items(args.data, args.method)
    llm, sampling = load_llm(args.model)
    prompts = make_prompts(llm.get_tokenizer(), [it[2:] for it in items])
    outs = llm.generate(prompts, sampling)

    # write string-match result, judge label, and final (string match OR judge 'correct') per field
    fields = ["match"] if args.data == "nq" else (["known"] if args.method == "closed_book" else ["org_acc", "sub_acc"])
    for r in rows:
        for f in fields:
            r[f"{f}_judge"] = None  # not sent to the judge (string match already correct)
            r[f"{f}_final"] = r[f]
    counts = {}
    for (i, f, *_), o in zip(items, outs):
        label = parse(o.outputs[0].text)
        rows[i][f"{f}_judge"] = label
        rows[i][f"{f}_final"] = label == "correct"
        counts[(f, label)] = counts.get((f, label), 0) + 1

    path = os.path.join(ROOT, "results", args.data, f"{args.method}.judged.jsonl")
    with open(path, "w") as fo:
        for r in rows:
            fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(rows)
    for f in fields:
        sm, fin = sum(r[f] for r in rows), sum(r[f"{f}_final"] for r in rows)
        lab = {l: counts.get((f, l), 0) for l in LABELS + ["parse_error"]}
        print(f"{args.data}/{args.method} {f}: string={100 * sm / n:.1f}  final={100 * fin / n:.1f}  "
              f"judged wrong-by-string: " + " ".join(f"{k}={v}" for k, v in lab.items()))
    print(f"-> {path}")


if __name__ == "__main__":
    main()
