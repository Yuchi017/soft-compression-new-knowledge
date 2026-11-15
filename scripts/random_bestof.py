"""Best of N random moves (section 6.3): per passage, 10 random moves of the same size as refinement
(scripts/pipeline_random_bestof.sh). Label-free choice: the move with the lowest reconstruction loss under the
original generator; oracle: any of the 10 answers correctly. Compared with the unrefined and the refined (K=10)
vectors, PISCO-like 45k model, match. Also: does the refined store have a lower reconstruction loss than the moves?
usage: python3 scripts/random_bestof.py   out: results/random_bestof.json
"""
import json, math, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
C = os.path.join(ROOT, "ckpt/Qwen3.5-4B_Qwen3.5-4B/qa_D_distill_from1400/final")
M = lambda p: {r["id"]: r["match"] > 0 for r in map(json.loads, open(p))}

def mcnemar(a, b):  # b better than a?
    n1 = sum(1 for x, y in zip(a, b) if not x and y); n2 = sum(1 for x, y in zip(a, b) if x and not y)
    n = n1 + n2
    return n1, n2, (min(1.0, 2 * sum(math.comb(n, k) for k in range(min(n1, n2) + 1)) / 2 ** n) if n else 1.0)

res = {}
for n in ("qca_test", "swap2_sub", "webqa2n1000"):
    comp, ref = M(f"{C}/qa_eval/{n}.jsonl"), M(f"{C}/qa_eval/{n}_refk10.jsonl")
    rand = [M(f"{C}/qa_eval/{n}_rand{s}.jsonl") for s in range(10)]
    loss = [json.load(open(f"{C}/random_bestof/loss_{n}_s{s}.json")) for s in range(10)]
    lref = json.load(open(f"{C}/random_bestof/loss_{n}_refk10.json"))
    ids = [i for i in comp if i in ref and all(i in r for r in rand) and all(i in l for l in loss) and i in lref]
    pick = {i: min(range(10), key=lambda s: loss[s][i]) for i in ids}
    best = {i: rand[pick[i]][i] for i in ids}
    worst = {i: rand[max(range(10), key=lambda s: loss[s][i])][i] for i in ids}
    acc = lambda d: sum(d[i] for i in ids) / len(ids)
    out = {"n": len(ids), "compressed": acc(comp), "refined": acc(ref),
           "random_mean": sum(acc(r) for r in rand) / 10, "random_min_seed": min(acc(r) for r in rand),
           "random_max_seed": max(acc(r) for r in rand),
           "best_by_recon": acc(best), "worst_by_recon": acc(worst), "oracle_any": sum(any(r[i] for r in rand) for i in ids) / len(ids),
           "refined_loss_below_all_moves": sum(lref[i] < min(l[i] for l in loss) for i in ids) / len(ids),
           "mean_loss_refined": sum(lref[i] for i in ids) / len(ids),
           "mean_loss_best_move": sum(min(l[i] for l in loss) for i in ids) / len(ids),
           "mean_loss_moves": sum(l[i] for l in loss for i in ids) / (10 * len(ids))}
    out["best_vs_compressed"] = mcnemar([comp[i] for i in ids], [best[i] for i in ids])
    out["refined_vs_best"] = mcnemar([best[i] for i in ids], [ref[i] for i in ids])
    res[n] = out
    print(n, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in out.items()})
json.dump(res, open(os.path.join(ROOT, "results/random_bestof.json"), "w"), indent=1)
