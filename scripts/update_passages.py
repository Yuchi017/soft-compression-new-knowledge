"""Passages for the 2026 knowledge updates (scripts/update_collect.py), 2026-11-12.

For each fact, the English Wikipedia articles of the subject and of the new value are fetched once (plain-text
extract, all sections) together with their revision id, so the exact text can be re-fetched later
(https://en.wikipedia.org/w/index.php?oldid=<revid>). Articles are cut into ~100-word windows of whole sentences
(scripts/fresh_collect.windows). A window is a candidate if it names the new value; candidates are ranked by
(names the subject or comes from the subject's article, mentions 2026, does not name the old value) and the best
one is kept per fact. The 128-token cut is applied after question writing, as for the other sets.
usage: nohup python3 -u scripts/update_passages.py > logs/update_passages.log &   (cached articles are not re-fetched)
out: data/update/articles.jsonl {title, revid, rev_timestamp, text}
     data/update/passages.jsonl {id, title, revid, context, names_old, mentions_2026} + the fact's fields
"""
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from fresh_collect import windows
from fresh_pilot import api

D = os.path.join(ROOT, "data/update")
low = lambda s: re.sub(r"\s+", " ", s or "").lower()


def fetch(title):
    p = api(action="query", prop="extracts|revisions", titles=title, explaintext=1, rvprop="ids|timestamp",
            redirects=1)["query"]["pages"][0]
    if "missing" in p or "revisions" not in p:
        return None
    text = re.sub(r"\n=+\s*[^=\n]+?\s*=+\n", "\n", "\n" + p.get("extract", ""))  # drop section headings
    return {"title": p["title"], "query_title": title, "revid": p["revisions"][0]["revid"],
            "rev_timestamp": p["revisions"][0]["timestamp"], "text": text.strip()}


def main():
    facts = [json.loads(l) for l in open(os.path.join(D, "facts.jsonl"))]
    art_path = os.path.join(D, "articles.jsonl")
    arts = {}
    if os.path.exists(art_path):
        for l in open(art_path):
            a = json.loads(l)
            arts[a["query_title"]] = a
    titles = sorted({t for f in facts for t in (f["subject_title"], f.get("new_title")) if t} - set(arts))
    print("articles to fetch", len(titles), flush=True)
    with open(art_path, "a") as fo:
        for i, t in enumerate(titles):
            a = fetch(t) or {"title": None, "query_title": t, "revid": None, "rev_timestamp": None, "text": ""}
            arts[t] = a
            fo.write(json.dumps(a, ensure_ascii=False) + "\n"); fo.flush()
            if i % 100 == 0:
                print(i, "/", len(titles), flush=True)
    n = 0
    with open(os.path.join(D, "passages.jsonl"), "w") as fo:
        for f in facts:
            new, old, subj = low(f["new_label"]), low(f["old_label"]), low(f["subject_label"])
            best = None
            for t, own in ((f["subject_title"], True), (f.get("new_title"), False)):
                a = arts.get(t) if t else None
                if not a or not a["text"]:
                    continue
                for w in windows(a["text"]):
                    lw = low(w)
                    if new not in lw:
                        continue
                    key = (own or subj in lw, "2026" in lw, old not in lw)
                    if best is None or key > best[0]:
                        best = (key, a, w)
            if best:
                key, a, w = best
                fo.write(json.dumps({**f, "title": a["title"], "revid": a["revid"], "context": w,
                                     "names_old": not key[2], "mentions_2026": key[1]}, ensure_ascii=False) + "\n")
                n += 1
    print("facts", len(facts), "with a passage", n)


if __name__ == "__main__":
    main()
