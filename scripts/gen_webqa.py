"""Web QA: one extractive question per FineFineWeb test passage, written by DeepSeek-V4-Pro on DeepInfra
(open weights, not a tested family; thinking is off by default there).

The answer must be a short span copied from the passage. Checks here (filtering is done later, with an LLM judge):
  answer occurs in the passage (case-insensitive), answer not in the question.
Key: ~/.deepinfra_key (OpenAI-compatible endpoint). Finished ids in --out are skipped, so an interrupted run restarts with the same command.

usage: python3 scripts/gen_webqa.py --n 20 --out data/processed/webqa_pilot20.jsonl
       python3 scripts/gen_webqa.py --out data/processed/webqa2_candidates.jsonl
out  : jsonl {id, domain, context, question, answer, type, in_passage, answer_in_question, model, usage}
"""
import argparse
import json
import os
import re
import sys
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROMPT_V1 = """You write one reading-comprehension question for a web passage.

Rules:
1. The answer is a short span (1-6 words) copied EXACTLY from the passage: a number, date, name, place, organization, product, or other specific term.
2. The question must be answerable from this passage alone, without outside knowledge.
3. Do not copy long phrases from the passage into the question; paraphrase.
4. Prefer facts specific to this passage over general knowledge that anyone could answer.
5. If the passage has no suitable specific fact, output {{"skip": true}}.

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""  # first question set (deleted 2026-10-29): questions often pointed at "the passage"; do not use
PROMPT_V2 = """You write one reading-comprehension question for a web passage. The question will later be asked together with several other, unrelated passages in random order, so it must make sense on its own.

Rules:
1. The answer is a short span (1-6 words) copied EXACTLY from the passage: a number, date, name, place, organization, product, or other specific term.
2. The question must be answerable from this passage alone, without outside knowledge.
3. The question must be self-contained: never refer to "the passage", "the text", "the article", "the author", "the writer", "the reviewer", "this product", "this recipe", or to positions such as "at the start" or "first". Instead, name the topic, person, product or event the question is about, so a reader who sees several passages knows which one it concerns.
4. Do not copy long phrases from the passage into the question; paraphrase.
5. Prefer facts specific to this passage over general knowledge that anyone could answer.
6. If the passage has no suitable specific fact, output {{"skip": true}}.

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""
PROMPT_V3 = """You write one reading-comprehension question for a Wikipedia passage about a 2026 event. The question will later be asked together with other, unrelated passages, so it must make sense on its own.

Rules:
1. The answer is a short span (1-6 words) copied EXACTLY from the passage: a number, date, name, place, organization, or other specific term.
2. The question must be answerable from this passage alone. Ask about a fact that is new in 2026 (who, how many, when, where, which), not one that was already known before 2026 (e.g. not which country a city is in, or who a long-standing leader is).
3. The question must be self-contained: never refer to "the passage", "the text" or "the article"; name the event, person or organization it is about.
4. Do not copy long phrases from the passage into the question; paraphrase.
5. If the passage has no suitable specific fact, output {{"skip": true}}.

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""  # post-cutoff Wikipedia set (scripts/fresh_collect.py)
PROMPT_V4 = """You write one reading-comprehension question for a web passage. The question will be shown to people who have NEVER seen the passage (and later asked together with the passage), so it must make sense on its own.

Step 1. Find the ANCHOR: a specific named thing in the passage that the question will be about: a person's full name, an organisation, company, brand or product model, a place, a dated event, a law, or the title of a book, film, song or study. Copy it exactly. If the passage names nothing specific enough for a stranger to look up (only "I", "we", "our company", "this product", a bare first name, a role, or generic advice), output {{"skip": true}}.

Step 2. Write the question about the anchor. Its answer is a different short span (1-6 words) copied EXACTLY from the passage.

Rules:
1. The question names the anchor, plus a place, date or other detail from the passage whenever that is needed to tell which real situation is meant.
2. Never refer to the passage or its author: no "the passage", "the article", "the text", "the author", "the writer", "the narrator", "the reviewer", "described", "mentioned", "listed", "according to the ...". Never use a bare first name, a role ("the CEO", "the painter") or a common noun ("the company", "the film", "the hotel") in place of a name.
3. The answer must not appear in the question, and the question must be answerable from this passage alone.
4. Paraphrase; do not copy long phrases from the passage.

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"anchor": "...", "question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""  # Web QA v3 candidate: anchor-first, skip pages without a nameable subject
PROMPT_V5 = """You write one reading-comprehension question for a web passage. The question will be shown to people who have NEVER seen the passage (and later asked together with the passage), so it must make sense on its own.

Step 1. Find the ANCHOR: a specific named thing in the passage: a person's full name, an organisation, company, brand or product model, a place, a dated event, a law or bill, or the title of a book, film, album, game or study. Copy it exactly from the passage.
Output {{"skip": true}} instead if any of these hold: the passage names nothing a stranger could look up (only "I", "we", "our company", "this product", a bare first name, a role); the passage is mainly advertising, spam, a list of keywords, or forum chatter; the passage gives instructions for weapons, explosives, drugs or other harm.

Step 2. Write a question that CONTAINS THE ANCHOR WORD FOR WORD and asks for a fact the passage states about it. The answer is a different short span (1-6 words) copied EXACTLY from the passage: a number, date, name, place, organisation, or specific term. The answer must not be the anchor, part of the anchor, or a description of it.

Rules:
1. Add a place, date or other detail from the passage when it is needed to tell which real situation is meant.
2. Never refer to the passage, its author or its setting: no "the passage", "the article", "the text", "the author", "the writer", "the speaker", "the poster", "the narrator", "the reviewer", "described", "mentioned", "listed", "according to the ...", "this crane", "next Monday", "currently". Never use a role ("the minister", "the cruise operator") or a common noun ("the company", "the film") where the passage gives a name.
3. The answer must not appear in the question; the question must be answerable from this passage alone.
4. Paraphrase; do not copy long phrases from the passage.

Bad: "What brand of flour did the speaker buy?"  Good: "Which flour brand does the Kitchn's no-knead bread recipe call for?"
Bad: "By when will the cruise operator finish installing Starlink?"  Good: "By when does Royal Caribbean plan to finish installing Starlink on its ships?"

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"anchor": "...", "question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""  # Web QA v3 candidate 2: anchor must be in the question; skip spam / harmful / nameless pages
PROMPT_V6 = """You write one reading-comprehension question for a web passage. The question will be shown to people who have NEVER seen the passage (and later asked together with the passage), so it must make sense on its own.

Step 1. Find the ANCHOR: a specific named thing in the passage: a person's full name, an organisation, company, brand or product model, a place, a dated event, a law or bill, or the title of a book, film, album, game or study. Copy it exactly from the passage.
Output {{"skip": true}} instead if any of these hold: the passage names nothing a stranger could look up (only "I", "we", "our company", "this product", a bare first name, a role); the passage is mainly advertising, spam, a list of keywords, or forum chatter; the passage gives instructions for weapons, explosives, drugs or other harm.

Step 2. Write a question that CONTAINS THE ANCHOR WORD FOR WORD and asks for a fact the passage states about it. The answer is a different short span (1-5 words) copied EXACTLY from the passage, and it must be a name (person, organisation, product, place, work), a number, a date, or a specific technical term; never a descriptive phrase ("patients with hearing issues", "on the car's roof"), a job title when a name is given, or a word that the question already contains in another form ("Haleakala" when the question says "Haleakala National Park", "China" when it says "Chinese"). The answer must not be the anchor, part of the anchor, or a description of it.

Rules:
1. Add a place, date or other detail from the passage when it is needed to tell which real situation is meant.
2. Never refer to the passage, its author or its setting: no "the passage", "the article", "the text", "the author", "the writer", "the speaker", "the poster", "the narrator", "the reviewer", "described", "mentioned", "listed", "according to the ...", "this crane", "next Monday", "currently". Never use a role ("the minister", "the cruise operator") or a common noun ("the company", "the film") where the passage gives a name.
3. The answer must not appear in the question; the question must be answerable from this passage alone.
4. Paraphrase; do not copy long phrases from the passage.

Bad: "What brand of flour did the speaker buy?"  Good: "Which flour brand does the Kitchn's no-knead bread recipe call for?"
Bad: "By when will the cruise operator finish installing Starlink?"  Good: "By when does Royal Caribbean plan to finish installing Starlink on its ships?"

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"anchor": "...", "question": "...", "answer": "<exact span>", "type": "number|date|person|place|org|other"}}

Passage:
{passage}"""  # Web QA v3 candidate 3: v5 + answer must be a name / number / date / term, not given away
PROMPTS = {1: PROMPT_V1, 2: PROMPT_V2, 3: PROMPT_V3, 4: PROMPT_V4, 5: PROMPT_V5, 6: PROMPT_V6}


def ask(key, model, passage, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt.format(passage=passage)}],
            "temperature": 0, "max_tokens": 300}
    for _ in range(4):
        r = requests.post("https://api.deepinfra.com/v1/openai/chat/completions", json=body, timeout=120,
                          headers={"Authorization": f"Bearer {key}"})
        if r.status_code == 200:
            d = r.json()
            text = d["choices"][0]["message"]["content"]
            m = re.search(r"\{.*\}", text, re.S)  # tolerate a stray code fence or sentence around the object
            return json.loads(m.group(0)) if m else {"skip": True, "raw": text}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


def norm(s):
    return re.sub(r"\s+", " ", s).strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.join(ROOT, "data/processed/finefineweb_test.jsonl"))
    ap.add_argument("--n", type=int, default=None)
    ap.add_argument("--model", default="deepseek-ai/DeepSeek-V4-Pro")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--version", type=int, default=2, choices=[1, 2, 3, 4, 5, 6])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    rows = [json.loads(l) for l in open(args.data)][:args.n]
    done = {json.loads(l)["id"] for l in open(args.out)} if os.path.exists(args.out) else set()
    todo = [r for r in rows if r["id"] not in done]

    def one(r):
        q, usage = ask(key, args.model, r["context"], PROMPTS[args.version])
        rec = {"id": r["id"], "domain": r.get("domain"), "context": r["context"], "model": args.model, "prompt_version": args.version, "usage": usage}
        if q.get("skip"):
            return {**rec, "skip": True}
        a, qs = q.get("answer", ""), q.get("question", "")
        return {**rec, "question": qs, "answer": a, "type": q.get("type"), "anchor": q.get("anchor"),
                "in_passage": bool(a) and norm(a) in norm(r["context"]), "answer_in_question": bool(a) and norm(a) in norm(qs)}

    tok_in = tok_out = tok_reason = cost = 0
    with open(args.out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for i, rec in enumerate(ex.map(one, todo), 1):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            u = rec["usage"]
            tok_in += u["prompt_tokens"]; tok_out += u["completion_tokens"]
            tok_reason += (u.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0
            cost += u.get("estimated_cost") or 0
            if i % 100 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    print(f"{len(todo)} new rows -> {args.out}; tokens in {tok_in} out {tok_out} (reasoning {tok_reason}), cost ${cost:.3f}", file=sys.stderr)


if __name__ == "__main__":
    main()
