"""What does each route fix? Question-level analysis on existing per-question outputs (no GPU), PISCO-like Qwen3.5-4B.

Routes from the 45k base (qa_D_distill_from1400/final):
  wiki   : more Wiki-only training (qa_D_wikimore/final, 195k Wiki questions)
  target : training on the target kind (Swap: newdata_swap_mix20580_D final; Web QA: newdata_webqa_mix_D final, 5k mix)
  refine : K=10 refinement of the base
1. Among questions the base gets wrong: who fixes them, described by answer surprisal (original generator, nats),
   memorized-answer rate of the base (Swap), entity type (Swap), and whether the raw-passage reader is right.
2. Does training take over refinement's fixes? R(t) = questions refinement fixes at checkpoint t (wrong compressed,
   right refined). For the Wiki trunk on Wiki, and for the Swap training curve on Swap: share of R(early) that later
   checkpoints answer without refinement, and size / overlap of R(t) with R(early).
3. Memorized-answer rate (Swap) along training and refinement.
out: results/what_fixed.json (+ printed tables)
"""
import json
import os
import statistics as st
from collections import Counter

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
BASE = "qa_D_distill_from1400/final"


def load(run, name):
    f = f"{CK}/{run}/qa_eval/{name}.jsonl"
    return {r["id"]: r for r in map(json.loads, open(f))} if os.path.exists(f) else None


def ok(rows, i):
    return rows[i]["match"] > 0


SURP = {s: {r["id"]: r["ans_ce"] for r in map(json.loads, open(f"results/uncertainty/{f}.jsonl"))}
        for s, f in (("swap2_sub", "swap_sub"), ("webqa2n1000", "webqa"), ("qca_test", "wiki"))}
NER = {r["id"]: r.get("ner") for r in map(json.loads, open("data/processed/qca_swap_v2_test1000.jsonl"))}
out = {}

# ---------------------------------------------------------------- 1. who fixes what
print("=== 1. who fixes what (questions the 45k base gets wrong)")
for data, target in (("swap2_sub", "newdata_swap_mix20580_D/final"), ("webqa2n1000", "newdata_webqa_mix_D/final")):
    b, r = load(BASE, data), load(BASE, data + "_refk10")
    w, t = load("qa_D_wikimore/final", data), load(target, data)
    raw = load("uncompressed", data)
    if w is None or t is None:
        print(data, "missing runs"); continue
    wrong = [i for i in b if not ok(b, i)]
    groups = {}
    for i in wrong:
        key = tuple(k for k, rows in (("wiki", w), ("target", t), ("refine", r)) if ok(rows, i)) or ("none",)
        groups.setdefault(key, []).append(i)
    res = {}
    print(f"-- {data}: base wrong {len(wrong)}; fixed by wiki {sum(ok(w, i) for i in wrong)}, target "
          f"{sum(ok(t, i) for i in wrong)}, refine {sum(ok(r, i) for i in wrong)}")
    for key in sorted(groups, key=lambda k: -len(groups[k])):
        ids = groups[key]
        row = {"n": len(ids), "surprisal": st.median(SURP[data][i] for i in ids if i in SURP[data]),
               "raw_right": sum(ok(raw, i) for i in ids) / len(ids)}
        if data == "swap2_sub":
            row["memorized"] = sum(b[i].get("org_leak", 0) > 0 for i in ids) / len(ids)
            row["ner"] = dict(Counter(NER[i] for i in ids).most_common(3))
        res["+".join(key)] = row
        print(f"   {'+'.join(key):20s} n={row['n']:4d} surpr {row['surprisal']:.2f} raw-right {row['raw_right']:.2f}"
              + (f" mem {row['memorized']:.2f} {row['ner']}" if 'memorized' in row else ""))
    # broken
    right = [i for i in b if ok(b, i)]
    res["broken"] = {k: sum(not ok(rows, i) for i in right) for k, rows in (("wiki", w), ("target", t), ("refine", r))}
    res["base_right"] = len(right)
    print("   broken among", len(right), "right:", res["broken"])
    out[f"who_{data}"] = res

# ---------------------------------------------------------------- 2. does training take over refinement's fixes?
print("\n=== 2. does training take over refinement's fixes?")
TRUNK = [("9k", "qa_D_distill_from1400/step-70"), ("27k", "qa_D_distill_from1400/step-210"), ("45k", BASE),
         ("90k", "qa_D_wikimore/step-350"), ("134k", "qa_D_wikimore/step-700"), ("179k", "qa_D_wikimore/step-1050"),
         ("195k", "qa_D_wikimore/final")]
SWAPC = [("0", BASE)] + [(f"{s * 64 / 1000:.0f}k", f"newdata_swap_mix20580_D/step-{s}") for s in (16, 80, 160, 240, 320)] + \
        [("2ep", "newdata_swap_mix20580_D/final")]
for title, data, curve in (("Wiki trunk on Wiki", "qca_test", TRUNK), ("Wiki trunk on Swap", "swap2_sub", TRUNK),
                           ("Wiki trunk on Web QA", "webqa2n1000", TRUNK), ("Swap training on Swap", "swap2_sub", SWAPC)):
    pts = [(lab, load(run, data), load(run, data + "_refk10")) for lab, run in curve]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    if len(pts) < 2:
        print(f"-- {title}: not enough checkpoints yet ({len(pts)})"); continue
    lab0, b0, r0 = pts[0]
    R0 = {i for i in b0 if not ok(b0, i) and ok(r0, i)}
    rows = []
    print(f"-- {title}: R({lab0}) = {len(R0)} questions refinement fixes at the first checkpoint")
    for lab, b, r in pts:
        Rt = {i for i in b if not ok(b, i) and ok(r, i)}
        taken = sum(ok(b, i) for i in R0) / len(R0)
        overlap = len(Rt & R0) / len(Rt) if Rt else 0
        new_wrong = {i for i in b if not ok(b, i)}
        rows.append({"ckpt": lab, "R_size": len(Rt), "R0_answered_without_refine": taken, "Rt_also_in_R0": overlap,
                     "acc": sum(ok(b, i) for i in b) / len(b), "acc_ref": sum(ok(r, i) for i in r) / len(r)})
        print(f"   {lab:5s} acc {rows[-1]['acc']:.3f} -> {rows[-1]['acc_ref']:.3f} | refine fixes {len(Rt):3d} | "
              f"R0 now right w/o refine {taken:.2f} | R(t) already in R0 {overlap:.2f}")
    out[f"takeover_{title}"] = rows

# ---------------------------------------------------------------- 3. memorized answers
print("\n=== 3. memorized-answer rate on Swap-Sub (org_leak), compressed -> refined")
for lab, run in [("45k base", BASE), ("195k Wiki", "qa_D_wikimore/final"), ("Swap 5k mix", "newdata_swap_mix20580_D/step-80"),
                 ("Swap 20k mix", "newdata_swap_mix20580_D/step-320"), ("Swap 2 epochs", "newdata_swap_mix20580_D/final")]:
    b, r = load(run, "swap2_sub"), load(run, "swap2_sub_refk10")
    if b is None or r is None:
        continue
    lb = sum(x.get("org_leak", 0) > 0 for x in b.values()) / len(b)
    lr = sum(x.get("org_leak", 0) > 0 for x in r.values()) / len(r)
    print(f"   {lab:14s} leak {lb:.3f} -> {lr:.3f}")
    out.setdefault("leak", {})[lab] = [lb, lr]
json.dump(out, open("results/what_fixed.json", "w"), indent=1)
