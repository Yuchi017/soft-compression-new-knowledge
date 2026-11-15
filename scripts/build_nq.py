"""Filter official NQ dev into a gold-passage QA set, truncated so every method sees the same text.

Keeps a question only if
  1. it has a long answer (gold paragraph) and a short answer, and the paragraph is <P> (no tables / lists)
  2. its short answer is unambiguous: every annotator marked exactly one span, all spans contain the
     shortest one (only boundary differences, e.g. "78%" vs "roughly 78%"), <= 5 words; not manually excluded
  3. the answer appears in the passage
  4. the answer survives shared truncation (src.windows.shared_truncate: the shorter of PISCO's and OSCAR's
     visible prefixes, cut at a word boundary), and the truncated passage fits both windows

usage: python scripts/build_nq.py
out  : data/processed/nq.jsonl, data/processed/nq.stats.json
"""
import glob
import html
import json
import os
import re
import sys
from collections import Counter

import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains, norm
from src.windows import fits_both, shared_truncate

MAX_ANSWER_WORDS = 5

# Manually reviewed (all 572 multi-variant questions): annotators' spans nest as strings but
# disagree semantically -> the short answer is one item of a list, or another annotator contradicts it.
EXCLUDE_IDS = {
    "-5501481664893105662": "electrons waves/particles: 'Einstein' vs list of 5 physicists",
    "6207806205046746204": "citizen kane: 'Hearst' vs Hearst + Insull + McCormick",
    "-8498615954207222098": "archie betty/veronica: 'Betty' vs 'neither issue made it clear'",
    "-4911625429276396291": "as you like it: '1603' vs 'uncertain'",
    "-6677440871585683891": "temple rebuilt: 'Herod' vs 'Likely Zerubbabel'",
}


def html_span_to_text(html_bytes: bytes, start: int, end: int) -> str:
    raw = html_bytes[start:end].decode("utf-8", errors="ignore")
    raw = re.sub(r"<[^>]+>", " ", raw)
    return " ".join(html.unescape(raw).split())


def main():
    stats, out = Counter(), []
    files = sorted(glob.glob(os.path.join(ROOT, "data", "natural_questions", "dev", "*.parquet")))
    for fn in tqdm(files, desc="shards"):
        for r in pq.read_table(fn).to_pylist():
            stats["0_total"] += 1
            doc, ann = r["document"], r["annotations"]
            question = r["question"]["text"]

            # 1. gold paragraph: first annotator with a long answer that also has a short answer
            idx = [i for i, la in enumerate(ann["long_answer"])
                   if la["start_token"] >= 0 and ann["short_answers"][i]["text"]]
            if not idx:
                continue
            stats["1_has_long_and_short"] += 1
            la = ann["long_answer"][idx[0]]
            if doc["tokens"]["token"][la["start_token"]] != "<P>":
                continue
            stats["2_paragraph_not_table"] += 1

            # 2. unambiguous short answer
            spans = [sa["text"] for sa in ann["short_answers"] if sa["text"]]
            if any(len(s) > 1 for s in spans):
                continue
            stats["3a_single_span"] += 1
            variants = sorted({s[0] for s in spans}, key=lambda a: len(norm(a)))
            answer = variants[0]
            if not norm(answer) or len(norm(answer).split()) > MAX_ANSWER_WORDS:
                continue
            if not all(contains(v, answer) for v in variants):
                continue
            stats["3b_consistent_short"] += 1
            if r["id"] in EXCLUDE_IDS:
                continue
            stats["3c_not_manually_excluded"] += 1

            # 3. answer in passage
            passage_full = html_span_to_text(doc["html"].encode("utf-8"), la["start_byte"], la["end_byte"])
            if not contains(passage_full, answer):
                continue
            stats["4_answer_in_passage"] += 1

            # 4. shared truncation
            passage = shared_truncate(question, passage_full)
            if not contains(passage, answer):
                continue
            stats["5_answer_after_truncation"] += 1
            assert fits_both(question, passage), r["id"]

            out.append({"id": r["id"], "question": question, "answer": answer, "answers": variants,
                        "title": doc["title"], "passage": passage, "passage_full": passage_full,
                        "truncated": len(passage) < len(passage_full)})

    stats["final"] = len(out)
    stats["truncated"] = sum(x["truncated"] for x in out)
    path = os.path.join(ROOT, "data", "processed", "nq")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".jsonl", "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(path + ".stats.json", "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=2)
    for k, v in sorted(stats.items()):
        print(f"{k:28s} {v}")
    print(f"-> {path}.jsonl")


if __name__ == "__main__":
    main()
