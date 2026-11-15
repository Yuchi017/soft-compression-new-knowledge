"""Build the 2026 real knowledge-update test set (Update) from scripts/gen_update.py output, 2026-11-12.

--stage pool : judged valid and standalone; passage cut with the shared 128-token window rule
               (src.windows.shared_truncate); the new answer must survive the cut. Format as Swap-Sub
               (sub_answers = new value, org_answers = previous value), so leak = the previous value is predicted.
               -> data/update/pool.jsonl
--stage final: drop questions that Qwen3.5-4B or Llama-3.2-3B already answers closed-book with the new value
               (scripts/closed_book.py on the pool, name update_pool), at most 2 per subject; then (v2, 2026-11-13,
               after a manual check of 100 items) keep one item per question (the same change is often stored under
               both the country and the office, e.g. "Madagascar" and "Prime Minister of Madagascar") and drop
               questions with several correct answers ("one of the deputy prime ministers"). The 285-item v1 is kept
               as data/processed/update_test_v1_285.jsonl; results on it are a superset, so v2 numbers are
               recomputed from the same per-question outputs (scripts/summarize_update.py).
               -> data/processed/update_test.jsonl, data/processed/pisco_gold_update.jsonl (contexts=[context])
"""
import argparse, re
import json
import os
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains
from src.windows import shared_truncate

U, P = os.path.join(ROOT, "data/update"), os.path.join(ROOT, "data/processed")
J = lambda f: [json.loads(l) for l in open(f)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["pool", "final"], required=True)
    args = ap.parse_args()
    if args.stage == "pool":
        q = {r["id"]: r for r in J(os.path.join(U, "questions.jsonl"))}
        n = Counter()
        with open(os.path.join(U, "pool.jsonl"), "w") as f:
            for j in J(os.path.join(U, "judged.jsonl")):
                n["judged"] += 1
                if not (j["valid"] and j.get("standalone")):
                    continue
                n["valid"] += 1
                r = q[j["id"]]
                ctx = shared_truncate(r["question"], r["context"])
                if not contains(ctx, r["answer"]):
                    continue
                n["kept"] += 1
                sub = list(dict.fromkeys([r["answer"], r["new_label"]]))
                f.write(json.dumps({"id": r["id"], "source": "update", "prop": r["prop_label"], "subject": r["subject_label"],
                                    "start": r["start"], "title": r["title"], "revid": r["revid"], "question": r["question"],
                                    "sub_answers": sub, "org_answers": [r["old_label"]], "context": ctx},
                                   ensure_ascii=False) + "\n")
        print(dict(n), Counter(r["prop"] for r in J(os.path.join(U, "pool.jsonl"))))
        return
    pool = J(os.path.join(U, "pool.jsonl"))
    known = set()
    for d in ("Qwen3.5-4B_Qwen3.5-4B", "Llama-3.2-3B-Instruct_Llama-3.2-3B-Instruct"):
        for r in J(os.path.join(ROOT, "ckpt", d, "closed_book/qa_eval/update_pool.jsonl")):
            if r["match"]:
                known.add(r["id"])
    per, seen, out, n = defaultdict(int), set(), [], Counter()
    qkey = lambda q: re.sub(r"\W+", " ", q.lower().replace("current ", "")).strip()
    for r in pool:
        if r["id"] in known or per[r["subject"]] >= 2:
            continue
        per[r["subject"]] += 1
        n["v1"] += 1
        if qkey(r["question"]) in seen:
            n["duplicate question"] += 1
            continue
        if re.search(r"\bone of\b|^who is an? ", r["question"].lower()):
            n["several answers"] += 1
            continue
        seen.add(qkey(r["question"]))
        out.append(r)
    print(f"pool {len(pool)}, known closed-book {len(known)}, kept {len(out)}", dict(n), Counter(r["prop"] for r in out))
    with open(os.path.join(P, "update_test.jsonl"), "w") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
    with open(os.path.join(P, "pisco_gold_update.jsonl"), "w") as f:
        f.writelines(json.dumps({"id": r["id"], "question": r["question"], "context": r["context"], "contexts": [r["context"]],
                                 "gold_pos": 0, "answers": r["sub_answers"], "org_answers": r["org_answers"]},
                                ensure_ascii=False) + "\n" for r in out)


if __name__ == "__main__":
    main()
