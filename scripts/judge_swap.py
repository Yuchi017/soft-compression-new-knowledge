"""LLM check of counterfactual candidates (scripts/build_qca_swap_v2.py), then the final test set.

The judge sees the original span, the substitute and the substituted passage, and answers yes / no: is the
substitute the same kind of thing as what it replaced in this context (a person for a person, a place for a place,
a date for a date, a number for a count, ...) and does the passage still read grammatically? Factual plausibility is
NOT asked: the passages are counterfactual on purpose.
Final set: accepted candidates aligned with pisco_qca_test1000 first, then the others, up to --n.

Runs in the `my_spec` env (vLLM), same judge model as scripts/answerability.py.
usage: CUDA_VISIBLE_DEVICES=<gpu> .../my_spec/bin/python scripts/judge_swap.py
out  : data/processed/qca_swap_v2_judge.jsonl (id, ok, raw), data/processed/qca_swap_v2_test1000.jsonl
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from judge import load_llm  # noqa: E402

PROMPT = """In the passage below, the {kind} "{old}" was replaced by "{new}".

Passage after the replacement: \"\"\"{passage}\"\"\"

Is "{new}" the same kind of thing as "{old}" in this context (for example a person for a person, a place for a
place, an organization for an organization, a date for a date, a number for a number, a title for a title), and
does the passage still read as grammatical English? Do NOT judge whether the new statement is true: the passage
is counterfactual on purpose.
Reply with exactly one word: yes or no."""

KIND = {"PERSON": "person", "GPE": "place", "LOC": "place", "FAC": "place", "ORG": "organization", "DATE": "date",
        "CARDINAL": "number", "QUANTITY": "quantity", "MONEY": "amount of money", "PERCENT": "percentage",
        "WORK_OF_ART": "title", "NORP": "nationality or group", "EVENT": "event", "PRODUCT": "product",
        "LANGUAGE": "language", "LAW": "law", "TIME": "time", "ORDINAL": "ordinal"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.6-35B-A3B-FP8")
    ap.add_argument("--n", type=int, default=1000)
    args = ap.parse_args()
    p = lambda name: os.path.join(ROOT, "data", "processed", name)
    with open(p("qca_swap_v2_candidates.jsonl")) as f:
        rows = [json.loads(l) for l in f]

    llm, sampling = load_llm(args.model)
    tok = llm.get_tokenizer()
    prompts = [tok.apply_chat_template([{"role": "user", "content": PROMPT.format(
        kind=KIND.get(r["ner"], "entity"), old=r["org_span"], new=r["sub_answers"][0], passage=r["sub_context"])}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False) for r in rows]
    outs = [o.outputs[0].text.strip() for o in llm.generate(prompts, sampling)]
    ok = [o.lower().split()[0].strip(".,:") == "yes" if o else False for o in outs]
    with open(p("qca_swap_v2_judge.jsonl"), "w") as f:
        for r, o, k in zip(rows, outs, ok):
            f.write(json.dumps({"id": r["id"], "ok": k, "raw": o}) + "\n")

    keep = [r for r, k in zip(rows, ok) if k and r["aligned"]] + [r for r, k in zip(rows, ok) if k and not r["aligned"]]
    keep = keep[:args.n]
    with open(p("qca_swap_v2_test1000.jsonl"), "w") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"judge: {sum(ok)}/{len(rows)} accepted; by type: " + "  ".join(
        f"{t}={sum(k for r, k in zip(rows, ok) if r['ner'] == t)}/{n}" for t, n in Counter(r["ner"] for r in rows).most_common(8)))
    print(f"final: {len(keep)} items, {sum(r['aligned'] for r in keep)} aligned with qca_test1000; types: " +
          "  ".join(f"{k}={v}" for k, v in Counter(r["ner"] for r in keep).most_common(8)))


if __name__ == "__main__":
    main()
