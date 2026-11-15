"""Real knowledge updates of 2026 (2026-11-12): Wikidata facts whose current value started in 2026 and replaced an
earlier value of the same property (that one has an end time from 2025 on). The earlier value is what a model trained
before 2026 remembers; the passage (current English Wikipedia, scripts/update_passages.py) states the new one.

Properties: head of government (P6), head of state (P35), CEO (P169), chairperson (P488), head coach (P286),
director / manager (P1037), officeholder (P1308). Subject must have an English Wikipedia article. (Member of sports
team, P54, was dropped: its query times out on the public endpoint even per month.)
Reproducibility: Wikidata changes daily, so every raw SPARQL result is kept with its query text and the UTC time it
was run (data/update/raw/<prop>.json); facts.jsonl is derived from these files only (--from_raw rebuilds it without
querying). Passages are pinned to Wikipedia revision ids in the next step.
usage: python3 scripts/update_collect.py [--from_raw]      out: data/update/raw/*.json, data/update/facts.jsonl
  {id, prop, prop_label, subject, subject_title, new, new_label, new_title, start, old, old_label, old_end}
"""
import argparse
import datetime as dt
import json
import os
import time
from urllib.parse import unquote

import requests

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
UA = {"User-Agent": "rag-compress-research/0.1 (academic, non-commercial)", "Accept": "application/sparql-results+json"}
PROPS = {"P6": "head of government", "P35": "head of state", "P169": "chief executive officer", "P488": "chairperson",
         "P286": "head coach", "P1037": "director / manager", "P1308": "officeholder"}
Q = """SELECT ?s ?sLabel ?art ?new ?newLabel ?newArt ?t ?old ?oldLabel ?tend WHERE {
  ?s p:%(p)s ?st . ?st ps:%(p)s ?new ; pq:P580 ?t .
  FILTER(?t >= "%(a)sT00:00:00Z"^^xsd:dateTime && ?t < "%(b)sT00:00:00Z"^^xsd:dateTime && ?t <= NOW())
  FILTER NOT EXISTS { ?st pq:P582 ?e }
  ?s p:%(p)s ?st2 . ?st2 ps:%(p)s ?old ; pq:P582 ?tend .
  FILTER(?old != ?new && ?tend >= "2025-01-01T00:00:00Z"^^xsd:dateTime)
  ?art schema:about ?s ; schema:isPartOf <https://en.wikipedia.org/> .
  OPTIONAL { ?newArt schema:about ?new ; schema:isPartOf <https://en.wikipedia.org/> . }
  SERVICE wikibase:label { bd:serviceParam wikibase:language "en". }
} LIMIT 20000"""


def sparql(q):
    for i in range(5):
        r = requests.get("https://query.wikidata.org/sparql", params={"query": q}, headers=UA, timeout=300)
        if r.status_code == 200:
            return r.json()["results"]["bindings"]
        time.sleep(30 * (i + 1))
    r.raise_for_status()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--from_raw", action="store_true", help="never query; use the saved raw results")
    ap.add_argument("--refresh", action="store_true", help="re-query even if a raw result is saved")
    args = ap.parse_args()
    raw_dir = os.path.join(ROOT, "data/update/raw")
    os.makedirs(raw_dir, exist_ok=True)
    out, seen = [], set()
    months = [f"2026-{m:02d}-01" for m in range(1, 13)] + ["2027-01-01"]
    for p, lab in PROPS.items():
        # member of sports team is too large for one query (timeout): one query per start month
        spans = list(zip(months[:-1], months[1:])) if p == "P54" else [("2026-01-01", "2027-01-01")]
        rows = []
        for a, b in spans:
            f_raw = os.path.join(raw_dir, f"{p}.json" if p != "P54" else f"{p}_{a[:7]}.json")
            if args.from_raw or (os.path.exists(f_raw) and not args.refresh):
                rows += json.load(open(f_raw))["bindings"]
                continue
            q = Q % {"p": p, "a": a, "b": b}
            t0 = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
            got = sparql(q)
            json.dump({"query": q, "endpoint": "https://query.wikidata.org/sparql", "run_utc": t0, "bindings": got},
                      open(f_raw, "w"), ensure_ascii=False)
            rows += got
            time.sleep(5)
        best = {}
        for b in rows:
            v = lambda k: b[k]["value"] if k in b else None
            key = (v("s"), v("new"))
            if key not in best or v("tend") > best[key]["old_end"]:  # the value it replaced = latest ended one
                best[key] = {"prop": p, "prop_label": lab, "subject": v("s").rsplit("/", 1)[1], "subject_label": v("sLabel"),
                             "subject_title": unquote(v("art").rsplit("/wiki/", 1)[1]).replace("_", " "),
                             "new": v("new").rsplit("/", 1)[1], "new_label": v("newLabel"),
                             "new_title": unquote(v("newArt").rsplit("/wiki/", 1)[1]).replace("_", " ") if v("newArt") else None,
                             "start": v("t")[:10], "old": v("old").rsplit("/", 1)[1], "old_label": v("oldLabel"),
                             "old_end": v("tend")[:10]}
        n = 0
        for (s, nw), r in best.items():
            if r["new_label"] == r["new"] or r["old_label"] == r["old"]:  # no English label
                continue
            r["id"] = f"upd:{r['subject']}:{p}:{r['new']}"
            if r["id"] not in seen:
                seen.add(r["id"]); out.append(r); n += 1
        print(p, lab, "rows", len(rows), "facts", n, flush=True)
        time.sleep(5)
    with open(os.path.join(ROOT, "data/update/facts.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    print("total", len(out))


if __name__ == "__main__":
    main()
