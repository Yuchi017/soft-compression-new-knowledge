"""Convert PISCO's fine-tuning data (maxoul/pisco_finetuning_data, 453k questions with their top-5 retrieved
docs) into (question, context, answers): context = the highest-ranked retrieved doc that contains a gold
answer, cut with the shared window rule (src.windows.shared_truncate); the answer must survive the cut.

NOTE: these are PISCO's own TRAINING questions -> use for train / val only, never as a test set.

usage: python scripts/build_pisco_qca.py
out  : data/processed/pisco_qca.jsonl          all converted questions (id, source, question, context, answers, doc_rank)
       data/processed/pisco_qca_sample.json    20 per source, pretty-printed for reading
       data/processed/pisco_qca.stats.json
"""
import glob
import json
import os
import sys
from collections import Counter, defaultdict

import pyarrow.parquet as pq
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from src.metrics import contains
from src.windows import OSCAR_PAIR_TOKENS, fits_both, shared_truncate, tokenizers

SOURCES = ["hotpotqa", "nq", "squad", "triviaqa", "msmarco", "adversarial_qa", "freebase", "sciq", "asqa", "wikiqa"]
MIN_DOC_TOKENS = 48  # same rule as build_triviaqa.py: question must leave room in OSCAR's window
N_SAMPLE = 20


def source_of(qid):
    return next((s for s in SOURCES if qid.startswith(s)), "other")


def main():
    files = sorted(glob.glob(os.path.join(ROOT, "data", "pisco_finetuning_data", "data", "*.parquet")))
    stats, out, sample = Counter(), [], defaultdict(list)
    tok_o = tokenizers()[1]
    for fn in files:
        for r in tqdm(pq.read_table(fn, columns=["q_id", "query", "labels", "docs"]).to_pylist(), desc=os.path.basename(fn)):
            src = source_of(r["q_id"])
            stats[f"{src}_0_total"] += 1
            answers = [a for a in r["labels"] if a.strip()]
            rank = next((k for k, d in enumerate(r["docs"]) if any(contains(d, a) for a in answers)), None)
            if rank is None:
                continue
            stats[f"{src}_1_doc_has_answer"] += 1
            if OSCAR_PAIR_TOKENS - len(tok_o(r["query"], "", add_special_tokens=True).input_ids) < MIN_DOC_TOKENS:
                continue
            context = shared_truncate(r["query"], r["docs"][rank])
            if not any(contains(context, a) for a in answers) or not fits_both(r["query"], context):
                continue
            stats[f"{src}_2_final"] += 1
            x = {"id": r["q_id"], "source": src, "question": r["query"], "context": context,
                 "answers": answers, "doc_rank": rank}
            out.append(x)
            if len(sample[src]) < N_SAMPLE:
                sample[src].append(x)

    proc = os.path.join(ROOT, "data", "processed")
    os.makedirs(proc, exist_ok=True)
    with open(os.path.join(proc, "pisco_qca.jsonl"), "w") as f:
        for x in out:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    with open(os.path.join(proc, "pisco_qca_sample.json"), "w") as f:
        json.dump(sample, f, ensure_ascii=False, indent=2)
    stats["final_total"] = len(out)
    with open(os.path.join(proc, "pisco_qca.stats.json"), "w") as f:
        json.dump(dict(sorted(stats.items())), f, indent=2)
    for s in SOURCES:
        print(f"{s:15s} total {stats[s + '_0_total']:6d}  doc_has_answer {stats[s + '_1_doc_has_answer']:6d}  "
              f"final {stats[s + '_2_final']:6d}")
    print("final_total", len(out))


if __name__ == "__main__":
    main()
