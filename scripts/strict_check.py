"""Stricter item check for the released test sets (after the manual check of 100 items per set found problems the
generation-time judge let through). Kimi-K2.6 on DeepInfra, thinking off, one call per item.

  fresh, webqa : standalone (strict): someone with NO document could ask this exact question, e.g. to a search engine,
                 and it would identify one specific entity / event (no "the passage", "described", "mentioned",
                 "the speaker", "this game", "the hotel", "this weekend", unresolved names or events); answer_ok: the
                 passage supports the answer and it fully answers the question (not truncated, no other equally
                 valid answer in the passage)
  swap         : type_ok: the substitute is the same kind of thing the question asks for (a city for "which city",
                 a person for "who", a date for "when", ...); orig_ok: the original answer is a correct answer to the
                 question in the real world; choice_ok: the question is not a choice between named options that
                 excludes the substitute; standalone as above
An item is clean when every check is true.

usage: python3 scripts/strict_check.py --set webqa
out  : data/processed/strict_<set>.jsonl {id, <checks>, reason, usage}
"""
import argparse
import ast
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/processed")
FILES = {"fresh": "fresh_test1000.jsonl", "webqa": "webqa5v2_test1000.jsonl", "swap": "qca_swap_v2_test1000.jsonl"}

STANDALONE = ("standalone: true only if someone with NO document at all could ask this exact question, e.g. to a "
              "search engine, and it would identify one specific entity or event. False if it points at a text "
              "(\"the passage\", \"according to the report/guidelines/instructions\", \"described\", \"mentioned\"), "
              "or relies on an unidentified person, thing, place or time (\"the speaker\", \"the writer\", \"the "
              "tutor\", \"this game\", \"the hotel on the lake\", \"the family\", \"the attack\", \"the fire\", "
              "\"this weekend\", a figure number), or names an event too vaguely to tell which one. Naming a specific entity is "
              "fine however obscure it is (a company, product, person, place, protein, law): the question only needs to "
              "make clear WHICH entity or event it is about, not be answerable from general knowledge.")

PROMPT_QA = """You check one reading-comprehension question written for a passage.

Passage:
{passage}

Question: {question}
Proposed answer: {answer}

Judge two things:
- """ + STANDALONE + """
- answer_ok: true only if the passage supports the proposed answer, the answer fully answers the question (not a truncated fragment, not just a restatement of words from the question), and the question is not ambiguous between several equally valid answers.

Output exactly one JSON object and nothing else:
{{"standalone": true or false, "answer_ok": true or false, "reason": "<at most 12 words>"}}"""

PROMPT_SWAP = """You check one item of a counterfactual QA set. In a real passage, the answer to a question was replaced by another entity (the substitute); the question is then asked on the edited passage, so the expected answer is the substitute. The substitute is deliberately counterfactual, which is fine. Judge only the following.

Question: {question}
Original (real) answer: {orig}
Substitute: {sub}
Edited passage:
{passage}

- type_ok: true only if the substitute is the same kind of thing the question asks for (a city for "which city", a country for "which country", a person for "who", a date for "when", a number for "how many", a film for "which film", ...). Judge the literal kind: false for a person in place of a city, a band or person in place of a cocktail, a county or region in place of a country, a city in place of a borough or a town, a country in place of a city, a spacecraft in place of a road, a company in place of a TV series, a medicine in place of a film, a place in place of a group, and the like.
- orig_ok: true only if the original answer is a correct answer to the question in the real world (false if it names a character instead of the work, the wrong person, a garbled name).
- choice_ok: false if the question asks to choose between named options ("A or B") and the substitute is not one of them; true otherwise.
- """ + STANDALONE + """

Output exactly one JSON object and nothing else:
{{"type_ok": true or false, "orig_ok": true or false, "choice_ok": true or false, "standalone": true or false, "reason": "<at most 12 words>"}}"""


def first(x):
    x = ast.literal_eval(x) if isinstance(x, str) and x.startswith("[") else x
    return x[0] if isinstance(x, list) else x


def ask(key, model, prompt):
    body = {"model": model, "temperature": 0, "max_tokens": 150, "reasoning_effort": "none",
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(8):
        try:
            r = requests.post("https://api.deepinfra.com/v1/openai/chat/completions", json=body, timeout=120,
                              headers={"Authorization": f"Bearer {key}"})
        except requests.RequestException:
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
        time.sleep(min(120, 5 * 2 ** attempt))  # 429 "model busy" / 5xx: back off
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--set", required=True, choices=list(FILES))
    ap.add_argument("--model", default="moonshotai/Kimi-K2.6")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ids_from", default=None, help="only these ids (a csv with an id column), e.g. the manual sample")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    out = args.out or os.path.join(D, f"strict_{args.set}.jsonl")
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [json.loads(l) for l in open(os.path.join(D, FILES[args.set]))]
    if args.ids_from:
        import csv
        keep = {r["id"] for r in csv.DictReader(open(args.ids_from, encoding="utf-8-sig"))}
        rows = [r for r in rows if r["id"] in keep]
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [r for r in rows if r["id"] not in done]
    checks = ["type_ok", "orig_ok", "choice_ok", "standalone"] if args.set == "swap" else ["standalone", "answer_ok"]

    def one(r):
        if args.set == "swap":
            p = PROMPT_SWAP.format(question=r["question"], orig=first(r["org_answers"]), sub=first(r["sub_answers"]),
                                   passage=r["context"])
        else:
            p = PROMPT_QA.format(passage=r["context"], question=r["question"], answer=first(r["answers"]))
        j, usage = ask(key, args.model, p)
        rec = {"id": r["id"], **{c: j.get(c) for c in checks}, "reason": j.get("reason"), "model": args.model,
               "usage": usage}
        rec["clean"] = all(rec[c] is True for c in checks)
        return rec

    cost = 0
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            cost += rec["usage"].get("estimated_cost") or 0
            if i % 200 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    recs = [json.loads(l) for l in open(out)]
    print(f"{args.set}: {len(todo)} checked, cost ${cost:.3f}; clean {sum(r['clean'] for r in recs)}/{len(recs)}; "
          + ", ".join(f"{c} {sum(r.get(c) is True for r in recs)}" for c in checks), file=sys.stderr)


if __name__ == "__main__":
    main()
