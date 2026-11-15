"""Post-cutoff passages from Wikipedia: articles about 2026 events, created in 2026 (after the training cutoff of
every tested model: Qwen3.5, Llama-3.2, Mistral-7B).

Titles: every article linked from an event line of Portal:Current_events/2026_<Month>_<D> (--start .. --end)
(titles containing "2026" first); kept if its first revision is from --created_after on (pilot: B-type sections of older
articles were too noisy -- edit links, reference lists -- so only new articles are used).
Passages: plain-text extract; the lead and the first paragraphs of up to two further sections (not See also /
References / ...), consecutive ~100-word windows cut at sentence ends (>= 50 words), at most --per_article. The final 128-token window is applied
after question writing (scripts/fresh_build.py), as for the other sets.
usage: nohup python3 -u scripts/fresh_collect.py > logs/fresh_collect.log &
out: data/fresh/articles.jsonl, data/fresh/passages.jsonl {id, title, created, day, event, section, context}
"""
import argparse
import datetime as dt
import json
import os
import re

from fresh_pilot import api, day_links

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JUNK = {"see also", "references", "external links", "notes", "further reading", "gallery", "citations", "sources",
        "bibliography", "footnotes", "explanatory notes"}


def windows(text, words=100, min_words=50):
    """Consecutive windows of whole sentences, each <= `words` words; short remainders dropped."""
    sents = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", text).strip())
    out, cur = [], []
    for s in sents:
        if cur and len(" ".join(cur + [s]).split()) > words:
            out.append(" ".join(cur))
            cur = []
        cur.append(s)
    out.append(" ".join(cur))
    return [w for w in out if len(w.split()) >= min_words]


def sections(title):
    p = api(action="query", prop="extracts", titles=title, explaintext=1, exsectionformat="wiki")["query"]["pages"][0]
    parts = re.split(r"\n(==+)\s*(.*?)\s*==+\n", "\n" + p.get("extract", ""))
    out = [("lead", parts[0])]
    for i in range(1, len(parts) - 2, 3):
        if parts[i] == "==":  # top-level sections only; their first paragraphs
            out.append((parts[i + 1], parts[i + 2]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2026-01-01")
    ap.add_argument("--end", default="2026-10-31")
    ap.add_argument("--created_after", default="2026-01-01")
    ap.add_argument("--per_article", type=int, default=8)
    args = ap.parse_args()
    D = os.path.join(ROOT, "data/fresh")
    art_path, psg_path = os.path.join(D, "articles.jsonl"), os.path.join(D, "passages.jsonl")
    done = {json.loads(l)["title"] for l in open(art_path)} if os.path.exists(art_path) else set()
    cache = os.path.join(D, "titles.json")
    if os.path.exists(cache):
        titles = json.load(open(cache))
    else:
        titles = {}
        d, end = dt.date.fromisoformat(args.start), dt.date.fromisoformat(args.end)
        while d <= end:
            for t, event in day_links(d):
                if t not in titles:
                    titles[t] = (d.isoformat(), event)
            d += dt.timedelta(days=1)
        json.dump(titles, open(cache, "w"), ensure_ascii=False)
    print(len(titles), "titles,", sum("2026" in t for t in titles), "with 2026", flush=True)
    # page ids grow with creation time: keep titles whose (redirect-resolved) page id is at least that of the first
    # article created on --created_after (moved drafts keep their older id and are dropped); creation is then
    # checked per page below
    first = api(action="query", list="logevents", letype="create", lestart=args.created_after + "T00:00:00Z",
                ledir="newer", lelimit=1, lenamespace=0)["query"]["logevents"][0]
    min_id = first["pageid"]
    print("first page created on", args.created_after, ":", first["title"], min_id, flush=True)
    names = [t for t in titles if t not in done]
    new = {}
    for i in range(0, len(names), 50):
        q = api(action="query", prop="info", titles="|".join(names[i:i + 50]), redirects=1)["query"]
        back = {r["to"]: r["from"] for r in q.get("redirects", [])}
        back.update({n["to"]: n["from"] for n in q.get("normalized", [])})
        for pg in q["pages"]:
            if pg.get("pageid", 0) >= min_id and not pg.get("missing"):
                src = back.get(pg["title"], pg["title"])
                src = back.get(src, src)
                new[pg["title"]] = titles.get(src) or titles.get(pg["title"]) or next(iter(titles.values()))
    titles = dict(sorted(new.items(), key=lambda kv: "2026" not in kv[0]))
    print(len(titles), "candidate new articles by page id", flush=True)
    fa, fp = open(art_path, "a"), open(psg_path, "a")
    n_new = n_psg = 0
    for k, (t, (day, event)) in enumerate(titles.items()):
        if t in done:
            continue
        pages = api(action="query", prop="revisions", titles=t, rvlimit=1, rvdir="newer", rvprop="timestamp",
                    redirects=1)["query"]["pages"]
        p = pages[0]
        ts = p["revisions"][0]["timestamp"] if "revisions" in p else None
        rec = {"title": t, "resolved": p.get("title"), "created": ts, "day": day, "event": event}
        rec["kept"] = bool(ts and ts >= args.created_after)
        fa.write(json.dumps(rec, ensure_ascii=False) + "\n"); fa.flush()
        if not rec["kept"]:
            continue
        n_new += 1
        got = 0
        for sec, text in sections(p["title"]):
            if got >= args.per_article or sec.lower() in JUNK:
                continue
            for w in windows(text):
                if got >= args.per_article:
                    break
                fp.write(json.dumps({"id": f"fresh:{p['pageid']}:{got}", "title": p["title"], "created": ts, "day": day,
                                     "event": event, "section": sec, "context": w}, ensure_ascii=False) + "\n")
                got += 1
        fp.flush()
        n_psg += got
        if k % 50 == 0:
            print(f"{k}/{len(titles)} titles, {n_new} new articles, {n_psg} passages", flush=True)
    print(f"done: {n_new} new articles, {n_psg} passages", flush=True)


if __name__ == "__main__":
    main()
