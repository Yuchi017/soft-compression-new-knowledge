"""Pilot for a post-cutoff QA set from Wikipedia (2026 events).

Source: Portal:Current_events/2026_<Month>_<D> daily pages -> linked articles. For each linked article, its creation
time (first revision):
  A (new): created in 2026 -> passage = start of the lead (an entity no tested model can have seen)
  B (update): created before 2026 and has a section whose heading mentions 2026 -> passage = start of that section
Passages: plain text, first ~100 words (cut at a sentence end). One question per passage, DeepSeek-V4-Pro on
DeepInfra with a Web QA v2-style prompt; for B the model also names the answer that was true BEFORE the update, if
the passage states one (-> leak).
usage: python3 scripts/fresh_pilot.py --days 2026-10-01:2026-10-10 --per_group 10
out: data/fresh/pilot_{articles,qa}.jsonl
"""
import argparse
import datetime as dt
import html
import json
import os
import re
import time

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
API = "https://en.wikipedia.org/w/api.php"
UA = {"User-Agent": "rag-compress-research/0.1 (academic, non-commercial)"}
SKIP = re.compile(r"^(File|Category|Wikipedia|Portal|Template|Help|List of|\d{4}$)|^(January|February|March|April|May|"
                  r"June|July|August|September|October|November|December)( \d+)?$")


def api(**p):
    p.update(format="json", formatversion=2)
    for i in range(6):
        time.sleep(2.0)  # stay well under the API rate limit
        r = requests.get(API, params=p, headers=UA, timeout=30)
        if r.status_code == 200:
            return r.json()
        time.sleep(30 * (i + 1))
    r.raise_for_status()


def day_links(day):
    title = f"Portal:Current events/{day.year} {day.strftime('%B')} {day.day}"
    wt = api(action="parse", page=title, prop="wikitext").get("parse", {}).get("wikitext", "")
    out = []
    for line in wt.splitlines():
        if not line.startswith("***") and not (line.startswith("**") and "[http" in line):
            continue  # event sentences only (not the topic headers)
        for t in re.findall(r"\[\[([^\]|#]+)", line):
            t = t.strip()
            if t and not SKIP.search(t):
                out.append((t, re.sub(r"\[http\S+ ([^\]]*)\]", "", line).strip("* ")))
    return out


def created(title):
    pages = api(action="query", prop="revisions", titles=title, rvlimit=1, rvdir="newer", rvprop="timestamp",
                redirects=1)["query"]["pages"]
    p = pages[0]
    return (p["title"], p["revisions"][0]["timestamp"]) if "revisions" in p else (None, None)


def strip_html(h):
    h = re.sub(r"<(style|table|sup)[^>]*>.*?</\1>", " ", h, flags=re.S)
    h = re.sub(r"<[^>]+>", " ", h)
    return re.sub(r"\s+", " ", html.unescape(h)).strip()


def cut(text, words=100):
    w = text.split()
    if len(w) <= words:
        return text
    s = " ".join(w[:words])
    end = max(s.rfind(". "), s.rfind(".\""))
    return s[:end + 1] if end > len(s) * 0.5 else s


def lead(title):
    p = api(action="query", prop="extracts", titles=title, explaintext=1, exintro=1)["query"]["pages"][0]
    return cut(p.get("extract", ""))


def section_2026(title):
    secs = api(action="parse", page=title, prop="sections").get("parse", {}).get("sections", [])
    for s in secs:
        if "2026" in s["line"]:
            h = api(action="parse", page=title, section=s["index"], prop="text").get("parse", {}).get("text", "")
            t = strip_html(h)
            t = re.sub(r"^\S.*?\[ edit \]\s*", "", t)  # heading
            t = re.sub(r"\[ edit \]", "", t)
            return s["line"], cut(t)
    return None, None


PROMPT = """You write one reading-comprehension question for a Wikipedia passage about recent events. The question will be asked together with other, unrelated passages, so it must make sense on its own.

Rules:
1. The answer is a short span (1-6 words) copied EXACTLY from the passage: a number, date, name, place, organization, or other specific term.
2. The question must be answerable from this passage alone, without outside knowledge, and must not be answerable from general knowledge before 2026.
3. Self-contained: never refer to "the passage", "the text" or "the article"; name the event, person or organization.
4. Do not copy long phrases from the passage into the question; paraphrase.
5. If the passage states that the answer replaced an earlier one (e.g. a new office holder, a new record, a new location), give that earlier answer as "previous" (copied exactly from the passage); otherwise "previous": null.
6. If the passage has no suitable specific fact, output {{"skip": true}}.

Output exactly one JSON object and nothing else:
{{"question": "...", "answer": "<exact span>", "previous": null, "type": "number|date|person|place|org|other"}}

Passage ({title}):
{passage}"""


def ask(key, title, passage):
    body = {"model": "deepseek-ai/DeepSeek-V4-Pro", "temperature": 0, "max_tokens": 200,
            "messages": [{"role": "user", "content": PROMPT.format(title=title, passage=passage)}]}
    r = requests.post("https://api.deepinfra.com/v1/openai/chat/completions", json=body, timeout=120,
                      headers={"Authorization": f"Bearer {key}"})
    r.raise_for_status()
    txt = r.json()["choices"][0]["message"]["content"]
    m = re.search(r"\{.*\}", txt, re.S)
    return json.loads(m.group(0)) if m else {"skip": True, "raw": txt}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", default="2026-10-01:2026-10-10")
    ap.add_argument("--per_group", type=int, default=10)
    args = ap.parse_args()
    a, b = (dt.date.fromisoformat(x) for x in args.days.split(":"))
    seen, arts = set(), []
    d = a
    while d <= b:
        for t, event in day_links(d):
            if t not in seen:
                seen.add(t)
                arts.append({"title": t, "day": d.isoformat(), "event": event})
        d += dt.timedelta(days=1)
    print(len(arts), "linked articles", flush=True)
    key = open(os.path.expanduser("~/.deepinfra_key")).read().strip()
    groups = {"A": [], "B": []}
    out_a = open(os.path.join(ROOT, "data/fresh/pilot_articles.jsonl"), "w")
    # A candidates: titles naming 2026 (event articles); B candidates: the other linked articles
    cand = {"A": [x for x in arts if "2026" in x["title"]], "B": [x for x in arts if "2026" not in x["title"]]}
    for g in ("A", "B"):
        for x in cand[g]:
            if len(groups[g]) >= args.per_group:
                break
            if g == "B":
                sec, txt = section_2026(x["title"])
                if not txt:
                    continue
            title, ts = created(x["title"])
            if not title or (g == "A") != (ts >= "2026-01-01"):
                continue
            x.update(resolved=title, created=ts, group=g)
            x.update(section=None, passage=lead(title)) if g == "A" else x.update(section=sec, passage=txt)
            if len(x["passage"].split()) < 40:
                continue
            out_a.write(json.dumps(x, ensure_ascii=False) + "\n"); out_a.flush()
            q = ask(key, title, x["passage"])
            if q.get("skip"):
                continue
            x.update(q)
            x["in_passage"] = q.get("answer", "").lower() in x["passage"].lower()
            groups[g].append(x)
            print(g, len(groups[g]), title, "|", q.get("question"), "->", q.get("answer"),
                  "| prev:", q.get("previous"), flush=True)
    with open(os.path.join(ROOT, "data/fresh/pilot_qa.jsonl"), "w") as f:
        for g in groups.values():
            f.writelines(json.dumps(x, ensure_ascii=False) + "\n" for x in g)


if __name__ == "__main__":
    main()
