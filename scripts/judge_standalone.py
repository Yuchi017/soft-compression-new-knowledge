"""Standalone judge for Web QA-style questions (Web QA v3 work). The judge sees ONLY the question, never the
passage, and must first write down which specific entity / event / document the question is about; a question whose
target it cannot name is not standalone. Validated against manual labels (data/human_check/webqa_clean100_claude.csv).

usage: python3 scripts/judge_standalone.py --data data/processed/webqa5v2_test1000.jsonl --ids_from data/human_check/webqa_clean100.csv --out X.jsonl
       python3 scripts/judge_standalone.py --data <jsonl with id, question> --out X.jsonl
out  : jsonl {id, question, target, standalone, reason, model, usage}
"""
import argparse
import csv
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

PROMPT = """A question-answering test set will show each question to people who have NOT seen any source text. Decide whether this question is STANDALONE: from the question alone, could a person identify exactly which specific real thing it asks about (a named person, organisation, company, product, place, event, law, work, dataset, ...), so they could look it up?

Question: {question}

The ANSWER is of course unknown to the reader; that is fine. Judge only the rest of the question: do the names and details it gives pin down ONE real situation, so that the answer is a fact about the world rather than about some unknown document? "Which Japanese company made a solo bid for Areva's transmission business?" is standalone (Areva's bid is one real event, even though the company is the unknown answer).

First write "target": the specific named thing or event the question is about (not the answer), using only words in the question. Then decide.
Standalone = false if any of these hold:
- it points at a source text or its author: "the passage", "the article", "the text", "the statement", "the report", "the study", "the review", "the author", "the writer", "the narrator", "the speaker", "described", "mentioned", "listed", "cited", "according to the ...";
- the key person, thing or place is only a bare first name, a role or a common noun without a name: "Andy", "the painter", "the company", "the apartment", "the hotel", "the film", "the novel", "the dance scene", "the new rules", "the proposal", "the tunnel", "the well";
- it depends on an unnamed time or setting: "this weekend", "this year", "the new policy", "the Kansas forecast", "the downtown plazas" of an unnamed city;
- the situation itself is unspecified, so different documents would give different answers ("Which city's mayor announced a new budget?" with no city, year or name).
Standalone = true if the target is a specific named thing, even if obscure (a small company, a local person with full name, a product model, a court case), or a general fact with one answer ("What tool measures valve clearance on a dirt bike?").

Output exactly one JSON object and nothing else:
{{"target": "...", "standalone": true or false, "reason": "<at most 12 words>"}}"""


def ask(key, model, prompt, reasoning):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 200}
    if reasoning is not None:
        body["reasoning_effort"] = reasoning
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
                return {"reason": "unparsed: " + text[:80]}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
        time.sleep(min(120, 5 * 2 ** attempt))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--ids_from", default=None)
    ap.add_argument("--model", default="moonshotai/Kimi-K2.6")
    ap.add_argument("--reasoning", default="none", help="reasoning_effort for the API ('' = do not send)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [json.loads(l) for l in open(args.data)]
    rows = [r for r in rows if r.get("question")]
    if args.ids_from:
        keep = {r["id"] for r in csv.DictReader(open(args.ids_from, encoding="utf-8-sig"))}
        rows = [r for r in rows if r["id"] in keep]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]
    reasoning = args.reasoning or None

    def one(r):
        j, usage = ask(key, args.model, PROMPT.format(question=r["question"]), reasoning)
        return {"id": r["id"], "question": r["question"], "target": j.get("target"), "standalone": j.get("standalone"),
                "reason": j.get("reason"), "model": args.model, "usage": usage}

    cost = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += rec["usage"].get("estimated_cost") or 0
    recs = [json.loads(l) for l in open(args.out)]
    print(f"{len(todo)} judged, cost ${cost:.3f}; standalone {sum(r['standalone'] is True for r in recs)}/{len(recs)}",
          file=sys.stderr)


if __name__ == "__main__":
    main()
