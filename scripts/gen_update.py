"""Questions for the 2026 knowledge updates (2026-11-12): written by DeepSeek-V4-Pro and judged by Kimi-K2.6 on
DeepInfra (temperature 0; the same writer / judge families as Web QA and Fresh, neither a tested backbone).

--stage write: for each passage of scripts/update_passages.py, one present-tense question about the fact (e.g. "Who is
  the head coach of FC St. Pauli?"), as a user would ask it today, without the year and without the previous holder;
  the answer is the new value copied exactly from the passage.
--stage judge: valid = the question is clear, the passage states the answer as the CURRENT value, and no other span
  fits. The judge is told today's date (a first run without it rejected 2026 events as "future"; kept in
  data/update/judged_v1_nodate.jsonl, not used).
Finished ids are skipped, so an interrupted run restarts with the same command. Key: ~/.deepinfra_key.
usage: python3 scripts/gen_update.py --stage write ; python3 scripts/gen_update.py --stage judge
out: data/update/questions.jsonl, data/update/judged.jsonl
"""
import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
D = os.path.join(ROOT, "data/update")
WRITE = """You write one question about a recent change of a fact, for a Wikipedia passage.

Fact: {prop} of {subject} is now {new} (since {start}; before that it was {old}).

Passage:
{passage}

Rules:
1. Ask, in the present tense, who/what currently holds this role, as a user would ask it today (e.g. "Who is the head coach of FC St. Pauli?", "Who is the prime minister of Slovenia?").
2. Do not mention the year, the date, or the previous holder in the question.
3. Name the subject clearly so the question makes sense on its own; never refer to "the passage" or "the article".
4. The answer is the new value as written in the passage: copy the shortest exact span of the passage that names it (1-6 words).
5. If the passage does not state the new value as the current holder of this role, output {{"skip": true}}.

Output exactly one JSON object and nothing else (no explanation, no markdown, no code fence):
{{"question": "...", "answer": "<exact span>"}}"""
JUDGE = """Today is 2026-11-12. Events dated up to today have happened; do not treat 2026 as the future.

You check one question about a recent change of a fact, written for a Wikipedia passage.

Passage:
{passage}

Question: {question}
Proposed answer: {answer}

Judge:
- valid: true only if (1) the question is clear and grammatical, (2) the passage states the proposed answer as the CURRENT answer to this question, and (3) no other span of the passage is an equally correct current answer.
- standalone: true if the question makes clear what it is about without pointing at "the passage" or "the article".

Output exactly one JSON object and nothing else (no explanation outside it, no markdown, no code fence):
{{"valid": true or false, "standalone": true or false, "reason": "<at most 12 words>"}}"""


def ask(key, model, prompt, extra):
    body = {"model": model, "temperature": 0, "max_tokens": 200, "messages": [{"role": "user", "content": prompt}], **extra}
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
                return {"unparsed": text[:200]}, d["usage"]
        if r.status_code == 400:
            raise RuntimeError(r.text[:300])
        time.sleep(min(60, 3 * 2 ** attempt))
    raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")


norm = lambda s: re.sub(r"\s+", " ", s or "").strip().lower()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["write", "judge"], required=True)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    if args.stage == "write":
        src, out, model, extra = "passages.jsonl", "questions.jsonl", "deepseek-ai/DeepSeek-V4-Pro", {}
    else:
        src, out, model, extra = "questions.jsonl", "judged.jsonl", "moonshotai/Kimi-K2.6", {"reasoning_effort": "none"}
    rows = [json.loads(l) for l in open(os.path.join(D, src))]
    if args.stage == "judge":
        rows = [r for r in rows if not r.get("skip") and r.get("in_passage") and not r.get("answer_in_question")]
    out = os.path.join(D, out)
    done = {json.loads(l)["id"] for l in open(out)} if os.path.exists(out) else set()
    todo = [r for r in rows if r["id"] not in done]

    def one(r):
        if args.stage == "write":
            prompt = WRITE.format(prop=r["prop_label"], subject=r["subject_label"], new=r["new_label"], start=r["start"],
                                  old=r["old_label"], passage=r["context"])
            q, usage = ask(key, model, prompt, extra)
            rec = {**r, "writer": model, "usage": usage}
            if q.get("skip") or "question" not in q:
                return {**rec, "skip": True, "raw": q}
            a, qs = q.get("answer", ""), q["question"]
            return {**rec, "question": qs, "answer": a, "in_passage": bool(a) and norm(a) in norm(r["context"]),
                    "answer_in_question": bool(a) and norm(a) in norm(qs)}
        j, usage = ask(key, model, JUDGE.format(passage=r["context"], question=r["question"], answer=r["answer"]), extra)
        return {"id": r["id"], "valid": j.get("valid"), "standalone": j.get("standalone"), "reason": j.get("reason"),
                "judge": model, "usage": usage}

    n = 0
    with open(out, "a") as f, ThreadPoolExecutor(args.workers) as ex:
        for rec in ex.map(one, todo):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush(); n += 1
    print(f"{n} new rows -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
