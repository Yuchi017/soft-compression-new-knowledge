"""LLM judge for Web QA candidates (scripts/gen_webqa.py): Kimi-K2.6 on DeepInfra, thinking off.

A different family from the question writer (DeepSeek) and from the tested backbones (Qwen, Llama, Mistral).
Only candidates that pass the string checks are judged (not skipped, answer in passage, answer not in question).
valid = the question is clear, the passage answers it with exactly this span, and no other answer fits.
general = the judge thinks it could be answered without the passage (kept; reported via Needs-passage instead).
Finished ids in --out are skipped, so an interrupted run restarts with the same command.

usage: python3 scripts/judge_webqa.py --data data/processed/webqa2_candidates.jsonl --out data/processed/webqa2_judged.jsonl
out  : jsonl {id, valid, general, reason, usage}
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

Judge:
- valid: true only if (1) the question is clear and grammatical, (2) the passage states the proposed answer as the answer to this question, and (3) no other span of the passage is an equally correct answer.
- general: true if a well-informed person could answer the question correctly without reading the passage.
- standalone: true if the question makes clear what it is about without pointing at "the passage", "the author", "this product", "at the start" and the like, so that a reader given this passage among several unrelated passages in random order knows which one it concerns.

Output exactly one JSON object and nothing else (no explanation outside it, no markdown, no code fence):
{{"valid": true or false, "general": true or false, "standalone": true or false, "reason": "<at most 12 words>"}}"""


def ask(key, model, row):
    body = {"model": model, "temperature": 0, "max_tokens": 120, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": PROMPT.format(passage=row["context"], question=row["question"],
                                                                   answer=row["answer"])}]}
    for attempt in range(10):  # back off on 429 "model busy" / 5xx (prompt unchanged)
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
            except (AttributeError, json.JSONDecodeError):  # no object, or a stray quote inside "reason"
                return {"valid": None, "reason": "unparsed: " + text[:80]}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default="moonshotai/Kimi-K2.6")
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [r for r in map(json.loads, open(args.data))
            if not r.get("skip") and r["in_passage"] and not r["answer_in_question"]][:args.n]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]

    def one(r):
        j, usage = ask(key, args.model, r)
        return {"id": r["id"], "valid": j.get("valid"), "general": j.get("general"), "standalone": j.get("standalone"), "reason": j.get("reason"),
                "model": args.model, "usage": usage}

    cost = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += rec["usage"].get("estimated_cost") or 0
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(f"{len(todo)} judged -> {args.out}; cost ${cost:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
