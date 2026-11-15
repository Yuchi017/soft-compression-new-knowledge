"""Accuracy against answering time, five passages per question (2026-11-13; App. cost section).
x: time to answer a batch of 16 questions with five passages each (prefill + 16 new tokens, LoRA merged, one L40S;
results/latency_merged.json, top5_bs16). y: QA accuracy (match) on Fresh@5 and Web QA@5 of the PISCO-like Qwen
models with 4 / 8 / 24 vectors per passage (trained on one passage), compressed (open) and refined (filled, K=10;
refinement runs at indexing, so it moves a point up, not right); the raw five passages (Qwen3.5-4B, 1.18 s) as a
dotted level, since its time lies far to the right.
usage (ragtrain env): python scripts/plot_acc_cost.py     out: paper_aaai_frontier/figs/acc_cost.pdf (+ .png)
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
RUN = {4: "qa_D_distill_mem4_from1400/final", 8: "qa_D_distill_from1400/final", 24: "qa_D_distill_mem24_from1400/final"}
SHADE = {4: "#9cc3ef", 8: "#4a90e2", 24: "#1a4f8f"}  # one hue, light -> dark = more vectors
RAW = "#5b5a56"
lat = json.load(open("results/latency_merged.json"))
acc = lambda d, n: json.load(open(f"{CK}/{d}/qa_eval/{n}.summary.json"))["metrics"]["match"]["mean"]

fig, axes = plt.subplots(1, 2, figsize=(6.8, 2.6), sharex=True)
for ax, (title, n) in zip(axes, [("Fresh, top 5", "fresh_top5"), ("Web QA, top 5", "webqa_top5")]):
    for v, d in RUN.items():
        x = lat[f"mem{v}"]["top5_bs16"]["e2e_s"]
        c, r = acc(d, n), acc(d, n + "_refk10")
        ax.plot([x, x], [c, r], color=SHADE[v], lw=2, zorder=1)
        ax.plot(x, c, "o", ms=8, mfc="white", mec=SHADE[v], mew=2, zorder=3)
        ax.plot(x, r, "o", ms=8, color=SHADE[v], mec="white", mew=1.2, zorder=3)
        ax.annotate(f"{v} vectors", (x, (c + r) / 2), xytext=(8, 0), textcoords="offset points", fontsize=7.5,
                    color="#3d3c39", va="center")
    xr, yr = lat["raw"]["top5_bs16"]["e2e_s"], acc("uncompressed", n)
    ax.axhline(yr, color=RAW, lw=1, ls=":", zorder=0)  # raw is far to the right (xr s); drawn as a level
    ax.text(0.505, yr - 0.015, f"raw passages: {yr:.3f} in {xr:.2f} s", fontsize=7.5, color="#3d3c39", va="top")
    ax.set_title(title, fontsize=9)
    ax.set_xlim(0.5, 0.67); ax.set_ylim(0.2, 0.95)
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.set_xlabel("answering time (s / batch of 16)", fontsize=8)
axes[0].set_ylabel("acc.", fontsize=8)
h = [plt.Line2D([], [], ls="", marker="o", ms=7, mfc="white", mec="#4a90e2", mew=2),
     plt.Line2D([], [], ls="", marker="o", ms=7, color="#4a90e2"),
     plt.Line2D([], [], ls=":", color=RAW)]
fig.legend(h, ["compressed", "+ refinement ($K{=}10$, at indexing)", "raw passages"], fontsize=7.5, frameon=False,
           loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.05))
fig.tight_layout(rect=(0, 0.07, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"paper_aaai_frontier/figs/acc_cost.{ext}", dpi=200, bbox_inches="tight")
