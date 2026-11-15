"""Gold-passage versions of our test sets in the row format of scripts/pisco_webqa5.py (one passage per question),
to run the published PISCO checkpoint on the Part-1 setting.

  pisco_gold_swap   : data/processed/qca_swap_v2_test1000.jsonl (Swap-Sub; answers = sub_answers, org_answers = leak)
  pisco_gold_nqswap : data/processed/std_nqswap_test1000.jsonl  (NQ-Swap, same fields)
  pisco_gold_webqa  : data/processed/webqa5v2_test1000.jsonl    (Web QA, the gold passage only)

usage: python scripts/build_pisco_gold.py
out: data/processed/pisco_gold_{swap,nqswap,webqa}.jsonl
"""
import json
import os

P = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data/processed")


def main():
    for name, src, swap in (("swap", "qca_swap_v2_test1000", True), ("nqswap", "std_nqswap_test1000", True),
                            ("webqa", "webqa5v2_test1000", False)):
        out = []
        for l in open(os.path.join(P, f"{src}.jsonl")):
            x = json.loads(l)
            c = x["sub_context"] if swap else x["context"]
            r = {"id": x["id"], "question": x["question"], "context": c, "contexts": [c], "gold_pos": 0,
                 "answers": x["sub_answers"] if swap else x["answers"]}
            if swap:
                r["org_answers"] = x["org_answers"]
            out.append(r)
        with open(os.path.join(P, f"pisco_gold_{name}.jsonl"), "w") as f:
            f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in out)
        print(name, len(out), type(out[0]["answers"]).__name__)


if __name__ == "__main__":
    main()
