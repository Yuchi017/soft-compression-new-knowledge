"""Answer-validity judge for Web QA v3 candidates (scripts/gen_webqa.py --version 5). Stricter than
scripts/judge_webqa.py on the answer itself, after the v3 pilot showed truncated answers, a role given where the
question asks for a name, answers nearly given away by the question, and vague answers. Kimi-K2.6 (a different family
from the DeepSeek question writer and from the tested backbones), thinking off, backoff on "model busy".

usage: python3 scripts/judge_webqa_v3.py --data data/webqa_v3/pilot_gen_v5.jsonl --out data/webqa_v3/pilot_valid_v5.jsonl
out  : jsonl {id, valid, complete, specific, not_given_away, general, reason, model, usage}; valid = all four true
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

PROMPT = """You check one reading-comprehension question written for a web passage.

Passage:
{passage}

Question: {question}
Proposed answer: {answer}

Judge each item strictly:
- correct: the passage states the proposed answer as the answer to this question, the question is clear and grammatical, and no other span of the passage is an equally correct answer.
- complete: the answer is a whole name, number, date or term, not cut off (e.g. not "Maria G." when the passage gives the full name) and without extra words that do not belong to it.
- specific: the answer is the specific kind of thing the question asks for (a person's name for "who" / "which minister", not their job title; a place for "where"), and not a vague phrase such as "people with a condition" or "a kind of product".
- not_given_away: the answer is not obvious from the wording of the question itself (e.g. asking which lake lies in Lake Tahoe State Park with the answer "Lake Tahoe", or which country's army ran the Japanese invasion with the answer "Japan").
- general: a well-informed person could answer correctly without the passage (reported, not a failure).

Output exactly one JSON object and nothing else:
{{"correct": true or false, "complete": true or false, "specific": true or false, "not_given_away": true or false, "general": true or false, "reason": "<at most 12 words>"}}"""


def ask(key, model, prompt):
    body = {"model": model, "temperature": 0, "max_tokens": 150, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(10):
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
                return {"reason": "unparsed: " + text[:80]}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="moonshotai/Kimi-K2.6")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [r for r in map(json.loads, open(args.data))
            if not r.get("skip") and r.get("in_passage") and not r.get("answer_in_question")]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    keys = ["correct", "complete", "specific", "not_given_away"]

    def one(r):
        j, usage = ask(key, args.model, PROMPT.format(passage=r["context"], question=r["question"], answer=r["answer"]))
        rec = {"id": r["id"], **{k: j.get(k) for k in keys + ["general"]}, "reason": j.get("reason"),
               "model": args.model, "usage": usage}
        rec["valid"] = all(rec[k] is True for k in keys)
        return rec

    cost = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += rec["usage"].get("estimated_cost") or 0
    recs = [json.loads(l) for l in open(args.out)]
    print(f"{len(todo)} judged, cost ${cost:.3f}; valid {sum(r['valid'] for r in recs)}/{len(recs)}; "
          + ", ".join(f"{k} {sum(r.get(k) is True for r in recs)}" for k in keys), file=sys.stderr)


if __name__ == "__main__":
    main()
