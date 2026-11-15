"""LaTeX rows for the cost appendix (2026-11-12): latency / break-even table from results/latency_merged.json and
results/cost_tradeoff.json (refinement time of each PISCO-like model), and the lr x K grid from the qa_eval summaries
(missing runs print \tbd). usage: python3 scripts/make_cost_tables.py
"""
import json
import os

lat = json.load(open("results/latency_merged.json"))
ct = json.load(open("results/cost_tradeoff.json"))
M = [("mem4", "4"), ("mem8", "8"), ("mem24", "24")]
cfg = [(t, n, b) for t, n in (("top1", 1), ("top5", 5), ("top20", 20)) for b in (1, 16)]
print("% latency rows: e2e seconds per batch (16 new tokens)")
for m, name in [("raw", "raw passages")] + [(m, f"{v} vectors") for m, v in M]:
    print(f"{name} & " + " & ".join(f"{lat[m][f'{t}_bs{b}']['e2e_s']:.2f}" for t, n, b in cfg) + r" \\")
print("% break-even rows (retrievals per passage), batch 16; K=10")
for m, v in M:
    cost = ct[m]["compress_s_per_passage"] + 10 * ct[m]["refine_step_s_per_passage"]
    comp = ct[m]["compress_s_per_passage"]
    cells = []
    for t, n in (("top1", 1), ("top5", 5), ("top20", 20)):
        save = (lat["raw"][f"{t}_bs16"]["e2e_s"] - lat[m][f"{t}_bs16"]["e2e_s"]) / 16 / n
        cells.append(f"{comp / save:.0f} / {cost / save:.0f}")
    print(f"{v} vectors & {ct[m]['compress_s_per_passage']:.3f} & {ct[m]['refine_step_s_per_passage']:.3f} & " + " & ".join(cells) + r" \\")

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
RUN = {"4": "qa_D_distill_mem4_from1400", "8": "qa_D_distill_from1400", "24": "qa_D_distill_mem24_from1400"}
SETS = [("swap2_sub", r"\textsc{Swap-Sub}"), ("webqa2n1000", r"\textsc{Web QA}"), ("qca_test", r"\textsc{Wiki}")]


def acc(run, name):
    f = f"{CK}/{run}/final/qa_eval/{name}.summary.json"
    return f"{json.load(open(f))['metrics']['match']['mean']:.3f}"[1:] if os.path.exists(f) else r"\tbd"


print("% grid rows")
for v, run in RUN.items():
    for s, sname in SETS:
        for lr, lrt in (("1e-2", r"$10^{-2}$"), ("3e-2", r"$3\cdot10^{-2}$")):
            cells = [acc(run, f"{s}_refk10" if (k == 10 and lr == "1e-2") else f"{s}_refk{k}_lr{lr}") for k in (5, 10, 30, 50)]
            print(f"{v} & {sname} & {lrt} & {acc(run, s) if lr == '1e-2' else ''} & " + " & ".join(cells) + r" \\")
