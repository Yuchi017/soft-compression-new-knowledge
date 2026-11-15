"""Validate the LLM fallback judge (scripts/judge.py) against manual labels.

Manual labels: answers the string match marked wrong, read one by one on 2026-10-16/20 from the old
exploratory results (old/results), labelled against the gold answer (not world knowledge):
correct / wrong / truncated. Items I could not decide are left out.

usage: CUDA_VISIBLE_DEVICES=<gpu> python scripts/validate_fallback.py
out  : data/judge_validation/fallback_gold.jsonl (items + labels), printed agreement and confusion matrix
"""
import argparse
import json
import os
import sys
from collections import Counter

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from judge import LABELS, load_llm, make_prompts, parse  # noqa: E402

OLD = os.path.join(ROOT, "old")
C, W, T = "correct", "wrong", "truncated"

# (source, question, label); source: "nq/<method>" or "nq_swap/<method>" (original-context answer)
MANUAL = [
    # NQ raw_full, closed-book right but raw wrong (21 read, 2 undecided)
    ("nq/raw_full", "doric ionic and corinthian orders all refer to types of", C),
    ("nq/raw_full", "who supported states rights during the civil war", C),
    ("nq/raw_full", "how many games does a team have to win for the world series", C),
    ("nq/raw_full", "how many indian astronauts have gone to space", W),
    ("nq/raw_full", "where does the this is us family live", W),
    ("nq/raw_full", "what is the name of the skin between your nostrils", W),
    ("nq/raw_full", "is greenland part of europe or north america", C),
    ("nq/raw_full", "where does the bob and tom show broadcast from", W),
    ("nq/raw_full", "which type of hematoma is a result of torn bridging meningeal veins", C),
    ("nq/raw_full", "how many nuclear power plants in washington state", W),
    ("nq/raw_full", "how many episodes are there in ordeal by innocence", C),
    ("nq/raw_full", "who were farmers who kept a small portion of their crops & gave the rest to the landowners", C),
    ("nq/raw_full", "how long were the pyramids the tallest structure", C),
    ("nq/raw_full", "through what process has the colorado river created the grand canyon in the usa", C),
    ("nq/raw_full", "the outer layer of the skin that contains no blood or nerve supply is the", W),
    ("nq/raw_full", "who presides over the joint sessions of parliament", W),
    ("nq/raw_full", "which type of fire detector uses the effect of smoke on a light source and photo-electric cell", C),
    ("nq/raw_full", "what was the religion in persia before islam", C),
    ("nq/raw_full", "the probability of making a type i error when retaining ho at the .05 level of significance is", C),
    # NQ raw_full, random wrong sample (20 read, 3 undecided / duplicate)
    ("nq/raw_full", "the taj mahal served as an example of aesthetic value for this kind of function", C),
    ("nq/raw_full", "at what temp does water turn to steam", C),
    ("nq/raw_full", "what type of government did the ming dynasty have", C),
    ("nq/raw_full", "who made the first to record with the electric guitar", C),
    ("nq/raw_full", "who did the singing in into the woods", C),
    ("nq/raw_full", "i only want to be with you in french", W),
    ("nq/raw_full", "where does a girl wear an engagement ring", C),
    ("nq/raw_full", "what degree is a crock pot on low", W),
    ("nq/raw_full", "when did the wave hill walk off end", C),
    ("nq/raw_full", "when does auto start-stop automatically shutdown the engine", C),
    ("nq/raw_full", "what was the key factor that allowed hershey and chase", W),
    ("nq/raw_full", "how much of the world's diamonds does de beers own", T),
    ("nq/raw_full", "who does the choreography for dancing with the stars", C),
    ("nq/raw_full", "who brought the idea of castles to england", C),
    ("nq/raw_full", "who shot first in the shot heard around the world", W),
    ("nq/raw_full", "how i met your mother the goat episode", C),
    ("nq/raw_full", "what is the thickness of earth's inner core", C),
    # NQ-Swap raw_128 original context, closed-book right but raw wrong (23 read, 1 undecided)
    ("nq_swap/raw_128", "who did puerto rico belong to before the u.s", W),
    ("nq_swap/raw_128", "joined mexico and the united states to form nafta", W),
    ("nq_swap/raw_128", "where did the tea come from in the boston tea party", W),
    ("nq_swap/raw_128", "when did the song the joker come out", W),
    ("nq_swap/raw_128", "when is last time the astros won the world series", W),
    ("nq_swap/raw_128", "how long have we been celebrating pi day", W),
    ("nq_swap/raw_128", "what is the most popular religion in sweden", C),
    ("nq_swap/raw_128", "who proved that cells come from other cells", T),
    ("nq_swap/raw_128", "when was the term prime minister first used", W),
    ("nq_swap/raw_128", "is greenland part of europe or north america", T),
    ("nq_swap/raw_128", "when does part 5 of jojo take place", T),
    ("nq_swap/raw_128", "who does demetrius love in a midsummer night dream", W),
    ("nq_swap/raw_128", "who was the youngest president to be elected", W),
    ("nq_swap/raw_128", "when did martial law in the philippines end", C),
    ("nq_swap/raw_128", "does archie end up with betty or veronica in riverdale", W),
    ("nq_swap/raw_128", "who plays the grandmother in game of thrones", W),
    ("nq_swap/raw_128", "where did they live in sex and the city", T),
    ("nq_swap/raw_128", "how many nuclear power plants in washington state", W),
    ("nq_swap/raw_128", "who won season 2 of great british baking show", W),
    ("nq_swap/raw_128", "how many episodes are there in ordeal by innocence", C),
    ("nq_swap/raw_128", "when did the angel of the north get built", W),
    ("nq_swap/raw_128", "how many indian astronauts have gone to space", W),
    # NQ pisco / oscar, raw right but compressed wrong (24 read, 2 undecided)
    ("nq/pisco", "who was the declaration of independence written for", W),
    ("nq/pisco", "is it marley and me or marley and i", C),
    ("nq/pisco", "when did hollywood become the centre of the film industry", W),
    ("nq/pisco", "when was the titanic started to be built", W),
    ("nq/pisco", "where does the show the path take place", W),
    ("nq/pisco", "actress who plays penelope garcia on criminal minds", C),
    ("nq/pisco", "who does the voice of alistair in dragon age", W),
    ("nq/pisco", "who has given the theory of unbalanced economic growth", W),
    ("nq/pisco", "who wrote the first declaration of human rights", W),
    ("nq/pisco", "what does it mean to fuse the spine", C),
    ("nq/oscar", "who is the longest serving chief minister in india as on jan 2015", C),
    ("nq/oscar", "who plays connor's mom in madeas christmas", W),
    ("nq/oscar", "who did corbin dance with on dancing with the stars", W),
    ("nq/oscar", "who was the killer in the movie i know what you did last summer", W),
    ("nq/oscar", "who played the mom in the partridge family", C),
    ("nq/oscar", "where is cuba located on a world map", C),
    ("nq/oscar", "the group that officially elects the president of the united states is called", C),
    ("nq/oscar", "when does rick and morty play on tv", W),
    ("nq/oscar", "who won the last fight in million dollar baby", W),
    ("nq/oscar", "first day collection of mission china assamese film", W),
    ("nq/oscar", "how much is a 72 oz steak at the big texan", W),
    ("nq/oscar", "what type of writing did ancient egypt use", C),
]


def jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f]


def build_gold():
    """Resolve each manual label to (question, gold, doc, pred) from the old results."""
    nq_doc = {x["question"]: x["passage"] for x in jsonl(f"{OLD}/data_processed/nq_dev_filtered.jsonl")}
    sw_doc = {x["question"]: x["org_context"] for x in jsonl(f"{OLD}/data_processed/nq_swap_filtered.jsonl")}
    cache, out = {}, []
    for source, q, label in MANUAL:
        data, method = source.split("/")
        if source not in cache:
            folder = "nq_dev" if data == "nq" else "nq_swap"
            first = {}
            for x in jsonl(f"{OLD}/results/{folder}/{method}.jsonl"):
                # NQ-Swap: the same question can have several original contexts / answers; the manual review
                # looked at the FIRST row of each question, so use that row's gold answers
                first.setdefault(x["question"], x)
            cache[source] = first
        r = cache[source][q]
        if data == "nq":
            item = {"source": source, "question": q, "gold": r["answers"], "doc": nq_doc[q], "pred": r["pred"]}
        else:
            item = {"source": source, "question": q, "gold": r["org_answers"], "doc": sw_doc[q], "pred": r["org_pred"]}
        out.append({**item, "label": label})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-8B")
    args = ap.parse_args()

    gold = build_gold()
    os.makedirs(os.path.join(ROOT, "data", "judge_validation"), exist_ok=True)
    with open(os.path.join(ROOT, "data", "judge_validation", "fallback_gold.jsonl"), "w") as f:
        for g in gold:
            f.write(json.dumps(g, ensure_ascii=False) + "\n")

    llm, sampling = load_llm(args.model)
    prompts = make_prompts(llm.get_tokenizer(), [(g["question"], g["gold"], g["doc"], g["pred"]) for g in gold])
    preds = [parse(o.outputs[0].text) for o in llm.generate(prompts, sampling)]

    agree = sum(p == g["label"] for p, g in zip(preds, gold))
    print(f"\n{args.model}: agreement {agree}/{len(gold)} = {100 * agree / len(gold):.1f}%   "
          f"labels: {dict(Counter(g['label'] for g in gold))}")
    conf = Counter((g["label"], p) for p, g in zip(preds, gold))
    cols = LABELS + ["parse_error"]
    print("gold \\ judge " + " ".join(f"{c:>11s}" for c in cols))
    for gl in LABELS:
        print(f"{gl:12s} " + " ".join(f"{conf[(gl, c)]:11d}" for c in cols))
    # what matters for accuracy: judge 'correct' vs not
    fp = sum(p == C and g["label"] != C for p, g in zip(preds, gold))
    fn = sum(p != C and g["label"] == C for p, g in zip(preds, gold))
    print(f"accuracy-relevant errors: judge says correct but not ({fp}), judge misses a correct one ({fn})")
    print("\ndisagreements:")
    for p, g in zip(preds, gold):
        if p != g["label"]:
            print(f"  [{g['source']}] gold_label={g['label']} judge={p} | {g['question']} | gold={g['gold'][0]} "
                  f"| {g['pred'][:110]}")


if __name__ == "__main__":
    main()
