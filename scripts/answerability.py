"""LLM filter: can the question be answered from the context alone?

The judge sees (question, context, gold answers) and answers yes / no: does the context by itself support the
gold answer (assuming the context is about the question's topic), without outside knowledge?
Used to drop items whose context merely contains the answer string (e.g. a number that happens to match) or
whose evidence was cut off.

Runs in the `my_spec` env (vLLM). Model: Qwen3.6-35B-A3B-FP8 by default.
usage:
  validate: CUDA_VISIBLE_DEVICES=<gpu> .../my_spec/bin/python scripts/answerability.py --validate
  filter  : CUDA_VISIBLE_DEVICES=<gpu> .../my_spec/bin/python scripts/answerability.py --data nq
            (--data: nq | nq_swap | pisco_qca | triviaqa_test | triviaqa_val | triviaqa_train | pisco_qca_val | pisco_qca_test | pisco_qca_train)
out     : data/processed/answerability/<data>.jsonl  (id, answerable, raw judge output)
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from judge import load_llm  # noqa: E402  (also puts the env's bin/ on PATH for vLLM)

PROMPT = """Decide whether a context passage, on its own, answers a question.

Question: {question}
Context: \"\"\"{context}\"\"\"
Gold answer(s): {gold}

Does the context itself state or directly support the gold answer to this question? You may assume the
context is about the topic of the question (e.g. a passage about a film need not repeat the film title), but
do NOT use outside knowledge: the key fact the question asks about must be in the context. Answer "no" if
the answer string only appears incidentally, or if the context lacks the information that links it to the
question.
Reply with exactly one word: yes or no."""

# manual labels on 60 items (scratch sample, 2026-10-21): index -> answerable
MANUAL_NO = {1, 5, 8, 21, 22, 24, 26, 27, 34, 38, 39, 49}


def fields(data):
    """(path, id key, context key, answers key) of each dataset."""
    p = lambda n: os.path.join(ROOT, "data", "processed", n)
    return {
        "nq": (p("nq.jsonl"), "id", "passage", "answers"),
        "nq_swap": (p("nq_swap.jsonl"), "id", "org_context", "org_answers"),
        **{f"triviaqa_{s}": (p(f"triviaqa_{s}.jsonl"), "id", "context", "answers") for s in ("train", "val", "test")},
        **{f"pisco_qca_{s}": (p(f"pisco_qca_{s}.jsonl"), "id", "context", "answers") for s in ("train", "val", "test")},
        "pisco_qca": (p("pisco_qca.jsonl"), "id", "context", "answers"),
    }[data]


def make_prompts(tok, items):
    out = []
    for q, ctx, gold in items:
        content = PROMPT.format(question=q, context=ctx, gold=" / ".join(gold[:10]))
        out.append(tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False))
    return out


def parse(text):
    w = text.strip().lower().split()
    return w[0].strip(".,:") == "yes" if w else False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--validate", action="store_true")
    ap.add_argument("--data", default=None)
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--sample", default=os.path.join(ROOT, "data", "judge_validation", "answerability_gold.json"))
    args = ap.parse_args()

    llm, sampling = load_llm(args.model)
    tok = llm.get_tokenizer()

    if args.validate:
        gold = json.load(open(args.sample))
        preds = [parse(o.outputs[0].text) for o in llm.generate(
            make_prompts(tok, [(g["question"], g["context"], g["answers"]) for g in gold]), sampling)]
        agree = sum(p == g["answerable"] for p, g in zip(preds, gold))
        fp = sum(p and not g["answerable"] for p, g in zip(preds, gold))
        fn = sum(not p and g["answerable"] for p, g in zip(preds, gold))
        print(f"\n{args.model}: agreement {agree}/{len(gold)} = {100 * agree / len(gold):.1f}%  "
              f"(manual: {sum(g['answerable'] for g in gold)} yes / {sum(not g['answerable'] for g in gold)} no)")
        print(f"  judge yes but manual no (keeps a bad item): {fp}   judge no but manual yes (drops a good item): {fn}")
        for k, (p, g) in enumerate(zip(preds, gold)):
            if p != g["answerable"]:
                print(f"  #{k} [{g['source']}] manual={g['answerable']} judge={p} | {g['question'][:80]} | {g['answers'][:2]}")
        return

    path, idk, ck, ak = fields(args.data)
    with open(path) as f:
        rows = [json.loads(l) for l in f]
    outs = llm.generate(make_prompts(tok, [(r["question"], r[ck], r[ak]) for r in rows]), sampling)
    out_dir = os.path.join(ROOT, "data", "processed", "answerability")
    os.makedirs(out_dir, exist_ok=True)
    n_yes = 0
    with open(os.path.join(out_dir, f"{args.data}.jsonl"), "w") as f:
        for r, o in zip(rows, outs):
            a = parse(o.outputs[0].text)
            n_yes += a
            f.write(json.dumps({"id": r[idk], "answerable": a, "raw": o.outputs[0].text.strip()}) + "\n")
    print(f"{args.data}: {n_yes}/{len(rows)} answerable ({100 * n_yes / len(rows):.1f}%)")


if __name__ == "__main__":
    main()
