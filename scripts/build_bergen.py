"""Part-2 test sets in PISCO's evaluation protocol (BERGEN): NQ, TriviaQA, HotpotQA (KILT dev), ASQA (dev), PopQA (test),
each question with its top-5 passages from BERGEN's released SPLADE-v3 + DeBERTa-v3 rerank runs over KILT-100w.

Queries and labels follow BERGEN's processors (modules/processors/{kilt,qa}_dataset_processor.py):
  kilt_nq / kilt_hotpotqa : kilt_tasks validation, labels = non-empty output answers
  kilt_triviaqa           : kilt_tasks triviaqa_support_only validation, questions from trivia_qa unfiltered.nocontext
  asqa                    : din0s/asqa dev, id = row index, labels = union of the short answers of all qa_pairs
  popqa                   : akariasai/PopQA test, id = "test<row>", labels = possible_answers
Passages: data/raw/bergen/kilt-100w_passages (dmrau/kilt-100w_passages; id = row index of BERGEN's KILT100w chunking),
runs:     data/raw/bergen/run.rerank.retriever.top_50.naver_splade-v3.rerank.top_50.<ds>.kilt-100w.dev.<reranker>.trec

usage (ragtrain env): python scripts/build_bergen.py [--k 5]
out: data/processed/bergen_<ds>.jsonl {id, question, answers, contexts [k, best first], context (= contexts[0])}
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import datasets
import pyarrow.compute as pc
import pyarrow.dataset as pads

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data/raw/bergen")
OUT = os.path.join(ROOT, "data/processed")
RUN = "run.rerank.retriever.top_50.naver_splade-v3.rerank.top_50.{}.kilt-100w.dev.naver_trecdl22-crossencoder-debertav3.trec"


def kilt_answers(ex):
    return [o["answer"] for o in ex["output"] if len(o["answer"]) > 0]


def queries(ds):
    """[(id, question, answers)] as BERGEN builds them."""
    if ds in ("kilt_nq", "kilt_hotpotqa"):
        d = datasets.load_dataset("facebook/kilt_tasks", ds.split("_")[1], split="validation")
        return [(ex["id"], ex["input"], kilt_answers(ex)) for ex in d]
    if ds == "kilt_triviaqa":
        d = datasets.load_dataset("facebook/kilt_tasks", "triviaqa_support_only", split="validation")
        tq = datasets.load_dataset("mandarjoshi/trivia_qa", "unfiltered.nocontext", split="validation")
        q = {i: x for i, x in zip(tq["question_id"], tq["question"])}
        return [(ex["id"], q[ex["id"]], kilt_answers(ex)) for ex in d if ex["id"] in q]
    if ds == "asqa":
        d = datasets.load_dataset("din0s/asqa", split="dev")
        return [(str(i), ex["ambiguous_question"], sorted({a for qa in ex["qa_pairs"] for a in qa["short_answers"]}))
                for i, ex in enumerate(d)]
    if ds == "popqa":
        d = datasets.load_dataset("akariasai/PopQA", split="test")
        return [(f"test{i}", ex["question"], json.loads(ex["possible_answers"])) for i, ex in enumerate(d)]
    raise ValueError(ds)


def read_run(path, k):
    ranked = defaultdict(list)
    for line in open(path):
        qid, _, doc, rank, _, _ = line.split()
        ranked[qid].append((int(rank), doc))
    return {q: [d for _, d in sorted(v)[:k]] for q, v in ranked.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--datasets", default="kilt_nq,kilt_triviaqa,kilt_hotpotqa,asqa,popqa")
    args = ap.parse_args()
    names = args.datasets.split(",")

    runs = {ds: read_run(os.path.join(RAW, RUN.format(ds)), args.k) for ds in names}
    need = sorted({d for r in runs.values() for docs in r.values() for d in docs})
    print(f"{len(need)} passages to fetch", flush=True)
    corpus = pads.dataset(sorted(glob.glob(os.path.join(RAW, "kilt-100w_passages/data/*.parquet"))), format="parquet")
    table = corpus.to_table(columns=["id", "content"], filter=pc.field("id").isin(need))
    text = dict(zip(table.column("id").to_pylist(), table.column("content").to_pylist()))
    print(f"fetched {len(text)}", flush=True)

    for ds in names:
        run, rows, missing = runs[ds], [], 0
        for qid, question, answers in queries(ds):
            if qid not in run or not answers:
                missing += 1
                continue
            ctx = [text[d] for d in run[qid]]
            rows.append({"id": f"{ds}_{qid}", "question": question, "answers": answers, "contexts": ctx, "context": ctx[0]})
        path = os.path.join(OUT, f"bergen_{ds}.jsonl")
        with open(path, "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        print(f"{ds}: {len(rows)} questions ({missing} without run or answers) -> {path}", flush=True)


if __name__ == "__main__":
    main()
