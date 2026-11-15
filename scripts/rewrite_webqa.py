"""Rewrite Web QA test questions so that each one is standalone (the manual check found ~30% that only make sense
next to the passage: "the narrator", "the statement", "Andy", "described", ...). The answer is kept; the rewrite only
adds identifying details from the passage (names, titles, places, dates, organisations). Already standalone questions
come back unchanged. DeepSeek-V4-Pro on DeepInfra (the Web QA generator), temperature 0, one call per item.

usage: python3 scripts/rewrite_webqa.py --ids_from data/human_check/webqa_clean100.csv --out data/processed/webqa_rewrite_pilot100.jsonl
       python3 scripts/rewrite_webqa.py --out data/processed/webqa_rewrite.jsonl      # all 1000
out  : jsonl {id, question_old, question, changed, answer, answer_in_question, model, usage}
"""
import argparse
import ast
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data/processed/webqa5v2_test1000.jsonl")

PROMPT = """You are editing a question-answering test set. Each question was written for a passage, and the test will also show the passage. But some questions only make sense when you can see the passage. Make the question STANDALONE: a person who has never seen the passage must know exactly which specific entity, event, work or document it asks about.

Passage:
{passage}

Question: {question}
Answer: {answer}

Rules:
- If the question is already standalone, return it unchanged.
- Otherwise rewrite it by adding identifying details that appear in the passage: full names, titles of works, organisations, places, dates. Replace references such as "the passage", "the article", "the statement", "the author", "the narrator", "described", "mentioned", "the company", "the film", "this product", or a bare first name with the specific name.
- Keep the same answer: the rewritten question must still be answered exactly by "{answer}" using the passage.
- Do not put the answer, or a part of it, in the question.
- Do not add facts that are not in the passage. Keep it one natural question, at most 35 words.
- If the passage gives no detail that could identify what is asked, still return your best rewrite and set "identifiable" to false.

Output exactly one JSON object and nothing else:
{{"question": "...", "identifiable": true or false}}"""


def first(x):
    x = ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    return x[0] if isinstance(x, list) else x


def norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s.lower())).strip()


def ask(key, model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 300}
    for attempt in range(8):
        try:
            r = requests.post("https://api.deepinfra.com/v1/openai/chat/completions", json=body, timeout=120,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException:
            time.sleep(5)
            continue
        if r.status_code == 200:
            d = r.json()
            text = d["choices"][0]["message"]["content"] or ""
            m = re.search(r"\{.*\}", text, re.S)
            try:
                return json.loads(m.group(0)), d["usage"]
            except (AttributeError, json.JSONDecodeError):
                return {"raw": text[:200]}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
        time.sleep(min(120, 5 * 2 ** attempt))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro")
    ap.add_argument("--ids_from", default=None, help="only these ids (a csv with an id column)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [json.loads(l) for l in open(DATA)]
    if args.ids_from:
        keep = {r["id"] for r in csv.DictReader(open(args.ids_from, encoding="utf-8-sig"))}
        rows = [r for r in rows if r["id"] in keep]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]

    def one(r):
        a = first(r["answers"])
        j, usage = ask(key, args.model, PROMPT.format(passage=r["context"], question=r["question"], answer=a))
        q = (j.get("question") or "").strip() or r["question"]
        return {"id": r["id"], "question_old": r["question"], "question": q,
                "changed": norm(q) != norm(r["question"]), "identifiable": j.get("identifiable"), "answer": a,
                "answer_in_question": norm(a) in norm(q), "model": args.model, "usage": usage}

    cost = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += rec["usage"].get("estimated_cost") or 0
    recs = [json.loads(l) for l in open(args.out)]
    print(f"{len(todo)} rewritten, cost ${cost:.3f}; changed {sum(r['changed'] for r in recs)}/{len(recs)}, "
          f"answer in question {sum(r['answer_in_question'] for r in recs)}, "
          f"not identifiable {sum(r['identifiable'] is False for r in recs)}", file=sys.stderr)


if __name__ == "__main__":
    main()
