"""Convert the released test sets (data/newinfo_testsets/<set>/test.jsonl, unzipped) back to the file names and
fields the scripts read (data/processed/...), so the paper's evaluation commands run unchanged.

usage: unzip -P <password> data/newinfo_testsets.zip -d data/   then   python scripts/release_to_processed.py
writes data/processed/{qca_swap_v2_test1000, swap5_test, update_test, fresh_test1000, fresh5_test,
webqa5v2_test1000}.jsonl
"""
import json, os, sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "data", "newinfo_testsets")
DST = sys.argv[2] if len(sys.argv) > 2 else os.path.join(ROOT, "data", "processed")


def load(s):
    with open(os.path.join(SRC, s, "test.jsonl"), encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def save(name, rows):
    os.makedirs(DST, exist_ok=True)
    with open(os.path.join(DST, name + ".jsonl"), "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{name}: {len(rows)}")


def top5(r):
    return {"contexts": r["contexts_top5"], "gold_pos": r["gold_pos"], "gold_bm25_rank": r["gold_bm25_rank"]}


def main():
    one, five = [], []
    for r in load("swap"):
        base = {"id": r["id"], "source": r["source"], "question": r["question"], "org_context": r["org_context"],
                "sub_context": r["context"], "org_answers": r["org_answers"], "sub_answers": r["answers"],
                "org_span": r["org_span"], "ner": r["entity_type"], "context": r["context"],
                "aligned": r["from_wiki_test"]}
        one.append(base)
        five.append({**base, **top5(r)})
    save("qca_swap_v2_test1000", one)
    save("swap5_test", five)

    save("update_test", [{"id": r["id"], "source": "update", "prop": r["property"], "subject": r["subject"],
                          "start": r["start"], "title": r["wikipedia_title"], "revid": r["wikipedia_revid"],
                          "question": r["question"], "sub_answers": r["answers"],
                          "org_answers": r["previous_answers"], "context": r["context"]} for r in load("update")])

    one, five = [], []
    for r in load("fresh"):
        one.append({"id": r["id"], "source": "fresh", "title": r["wikipedia_title"], "created": r["article_created"],
                    "day": r["event_day"], "question": r["question"], "answers": r["answers"],
                    "context": r["context"]})
        five.append({"id": r["id"], "title": r["wikipedia_title"], "question": r["question"],
                     "answers": r["answers"], "context": r["context"], **top5(r)})
    save("fresh_test1000", one)
    save("fresh5_test", five)

    save("webqa5v2_test1000", [{"id": r["id"], "domain": r["domain"], "question": r["question"],
                                "answers": r["answers"], "context": r["context"], **top5(r),
                                "type": r["answer_type"], "self_contained": r["self_contained"]}
                               for r in load("webqa")])


if __name__ == "__main__":
    main()
