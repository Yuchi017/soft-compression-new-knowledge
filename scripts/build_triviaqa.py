"""Build TriviaQA train / val / test: each question paired with ONE answer-bearing chunk that fits the
compressors' window (same shared-window rule as NQ), plus all answer aliases.

Sources:
  KILT TriviaQA (facebook/kilt_tasks, triviaqa_support_only): provenance = Wikipedia article + paragraph +
      character span of the answer, on the KILT Wikipedia snapshot (PISCO's kilt-128 collection comes from
      the same snapshot)                                           -> data/kilt_tasks/
  TriviaQA unfiltered.nocontext (mandarjoshi/trivia_qa): question text and answer aliases (KILT omits the
      question text)                                               -> data/trivia_qa/
  KILT Wikipedia, only the referenced articles (scripts/fetch_kilt_wiki.py) -> data/kilt_wiki/

Chunk: the sentence holding the annotated answer span, grown sentence by sentence (previous, next, ...)
while it still fits both windows (src.windows.fits_both); if one sentence is too long, a window around
the answer cut with src.windows.shared_truncate. The answer (any alias) must be inside the chunk.

Questions leaving < 48 tokens for the document in OSCAR's (question, doc) window are dropped.
Splits: test = KILT dev; val = 2,000 random KILT train questions (seed 0); train = remaining KILT train.
Test questions whose text also appears in train/val are dropped.

usage: python scripts/build_triviaqa.py
out  : data/processed/triviaqa_{train,val,test}.jsonl  (id, question, context, answers)
       data/processed/triviaqa.stats.json
"""
import json
import os
import random
import re
import sys
from collections import Counter

import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains, norm
from src.windows import OSCAR_PAIR_TOKENS, fits_both, shared_truncate, tokenizers

N_VAL = 2000
MIN_DOC_TOKENS = 48  # OSCAR packs (question, doc) into 131 tokens: skip questions that leave less room
SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])")


def load_questions():
    q = {}
    for s in ("train", "validation"):
        path = os.path.join(ROOT, "data", "trivia_qa", "unfiltered.nocontext", f"{s}-00000-of-00001.parquet")
        for r in pq.read_table(path, columns=["question_id", "question", "answer"]).to_pylist():
            a = r["answer"]
            aliases = list(dict.fromkeys([a["value"]] + list(a["aliases"])))
            q[r["question_id"]] = (r["question"], aliases)
    return q


def load_articles():
    arts = {}
    with open(os.path.join(ROOT, "data", "kilt_wiki", "triviaqa_articles.jsonl")) as f:
        for line in f:
            d = json.loads(line)
            arts[d["wikipedia_id"]] = d["text"]
    return arts


def build_chunk(question, paragraph, a_start, a_end):
    """Sentence-level window around paragraph[a_start:a_end] that fits both compressors."""
    # sentence boundaries as character offsets
    spans, pos = [], 0
    for s in SENT_SPLIT.split(paragraph):
        i = paragraph.index(s, pos)
        spans.append((i, i + len(s)))
        pos = i + len(s)
    k = next((j for j, (s, e) in enumerate(spans) if s <= a_start < e), None)
    if k is None:
        return None
    lo = hi = k
    text = lambda: paragraph[spans[lo][0]:spans[hi][1]].strip()
    if not fits_both(question, text()):
        # one sentence is already too long: start a little before the answer, then shared truncation
        start = paragraph.rfind(" ", spans[k][0], max(spans[k][0], a_start - 200)) + 1
        return shared_truncate(question, paragraph[start:spans[k][1]].strip())
    grew = True
    while grew:
        grew = False
        for step in ("prev", "next"):
            if step == "prev" and lo > 0:
                lo -= 1
                if fits_both(question, text()):
                    grew = True
                else:
                    lo += 1
            if step == "next" and hi < len(spans) - 1:
                hi += 1
                if fits_both(question, text()):
                    grew = True
                else:
                    hi -= 1
    return text()


def main():
    questions, articles = load_questions(), load_articles()
    stats, splits = Counter(), {"train": [], "test": []}
    for kilt_split, out_split in (("train", "train"), ("validation", "test")):
        path = os.path.join(ROOT, "data", "kilt_tasks", "triviaqa_support_only", f"{kilt_split}-00000-of-00001.parquet")
        for r in tqdm(pq.read_table(path).to_pylist(), desc=kilt_split):
            stats[f"{out_split}_0_kilt"] += 1
            if r["id"] not in questions:
                continue
            stats[f"{out_split}_1_has_question"] += 1
            question, aliases = questions[r["id"]]
            q_tokens = len(tokenizers()[1](question, "", add_special_tokens=True).input_ids)
            if OSCAR_PAIR_TOKENS - q_tokens < MIN_DOC_TOKENS:
                continue
            stats[f"{out_split}_1b_question_fits_window"] += 1
            provs = [p for o in r["output"] for p in o["provenance"]]
            if not provs:
                continue
            stats[f"{out_split}_2_has_provenance"] += 1
            chunk = None
            for p in provs:  # first provenance that yields a valid chunk
                text = articles.get(p["wikipedia_id"])
                if text is None or p["start_paragraph_id"] != p["end_paragraph_id"] \
                        or p["start_paragraph_id"] >= len(text):
                    continue
                para = text[p["start_paragraph_id"]].strip()
                a_start, a_end = p["start_character"], p["end_character"]
                if not any(contains(para[a_start:a_end], a) or contains(a, para[a_start:a_end]) for a in aliases):
                    continue  # annotated span does not line up with an alias
                c = build_chunk(question, para, a_start, a_end)
                if c and any(contains(c, a) for a in aliases) and fits_both(question, c):
                    chunk = c
                    break
            if chunk is None:
                continue
            stats[f"{out_split}_3_final"] += 1
            splits[out_split].append({"id": r["id"], "question": question, "context": chunk, "answers": aliases})

    # val from train; drop test questions whose text appears in train/val
    random.seed(0)
    random.shuffle(splits["train"])
    splits["val"], splits["train"] = splits["train"][:N_VAL], splits["train"][N_VAL:]
    seen = {norm(x["question"]) for s in ("train", "val") for x in splits[s]}
    before = len(splits["test"])
    splits["test"] = [x for x in splits["test"] if norm(x["question"]) not in seen]
    stats["test_4_dropped_dup_with_train"] = before - len(splits["test"])

    os.makedirs(os.path.join(ROOT, "data", "processed"), exist_ok=True)
    for s in ("train", "val", "test"):
        with open(os.path.join(ROOT, "data", "processed", f"triviaqa_{s}.jsonl"), "w") as f:
            for x in splits[s]:
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
        stats[f"size_{s}"] = len(splits[s])
    with open(os.path.join(ROOT, "data", "processed", "triviaqa.stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=2)
    for k, v in sorted(stats.items()):
        print(f"{k:34s} {v}")


if __name__ == "__main__":
    main()
