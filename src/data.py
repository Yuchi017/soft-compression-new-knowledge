"""Dataset loading.

Sources (open data):
  NQ      : official Natural Questions dev split
            https://huggingface.co/datasets/google-research-datasets/natural_questions  -> data/natural_questions/dev/
  NQ-Swap : Longpre et al. 2021, HF version https://huggingface.co/datasets/pminervini/NQ-Swap -> data/nq_swap/
            (all 1,667 NQ-Swap questions come from official NQ dev)
Filtered + truncated versions are produced by scripts/build_nq.py and scripts/build_nq_swap.py.
"""
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data")


def _jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def load_nq() -> list[dict]:
    """Filtered NQ dev. Fields: id, question, answer, answers, title, passage (truncated, use this),
    passage_full, truncated."""
    return _jsonl(os.path.join(DATA, "processed", "nq.jsonl"))


def load_nq_swap() -> list[dict]:
    """Filtered NQ-Swap. Fields: id, qid, question, org_answers, sub_answers,
    org_context / sub_context (truncated, use these), org_context_full / sub_context_full."""
    return _jsonl(os.path.join(DATA, "processed", "nq_swap.jsonl"))


def load_nq_swap_raw() -> pd.DataFrame:
    """Unfiltered NQ-Swap (4,746 rows), only for scripts/build_nq_swap.py."""
    df = pd.read_parquet(os.path.join(DATA, "nq_swap", "data", "dev-00000-of-00001.parquet"))
    for c in ("org_answer", "sub_answer"):
        df[c] = df[c].map(list)
    return df
