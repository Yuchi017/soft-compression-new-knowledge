"""Stream the KILT knowledge source (37 GB JSONL) and keep only the articles in a given id list.

usage: curl -s https://dl.fbaipublicfiles.com/KILT/kilt_knowledgesource.json | \
       python scripts/fetch_kilt_wiki.py data/kilt_tasks/triviaqa_needed_wiki_ids.json data/kilt_wiki/triviaqa_articles.jsonl
"""
import json
import re
import sys

need = set(json.load(open(sys.argv[1])))
out = open(sys.argv[2], "w")
pat = re.compile(r'"wikipedia_id":\s*"(\d+)"')
seen = kept = 0
for line in sys.stdin:
    seen += 1
    m = pat.search(line[:400])
    if m and m.group(1) in need:
        d = json.loads(line)
        out.write(json.dumps({"wikipedia_id": d["wikipedia_id"], "title": d["wikipedia_title"],
                              "text": d["text"]}, ensure_ascii=False) + "\n")
        kept += 1
    if seen % 500000 == 0:
        print(f"seen {seen} kept {kept}/{len(need)}", flush=True)
out.close()
print(f"DONE seen {seen} kept {kept}/{len(need)}", flush=True)
