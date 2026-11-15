"""Branch figure in the style of scripts/plot_newdata_scale.py (PISCO-like Qwen3.5-4B, match, K=10 refinement):
from step 1050 of the long Wiki run, the last 475 steps on new-kind questions mixed 1:1 with Wiki ones (color,
shaded = refinement's gain, numbers = gain) or on more Wiki questions (gray, solid = compressed, dashed = refined).
Dotted: the raw passage. x: steps after the branch point (new-kind run: 64 new questions per step).
usage (ragtrain env): python scripts/plot_branch.py      out: paper/figs/wiki_vs_hybrid.pdf (+ .png)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
GRAY, DARK = "#8a8984", "#52514e"
TASKS = [("Swap-Sub", "swap2_sub", "branch700_swap_D", "#c2571a"), ("Web QA", "webqa2n1000", "branch700_webqa_D", "#2a78d6")]
WIKI = [(0, "qa_D_wikimore/step-700"), (350, "qa_D_wikimore/step-1050"), (475, "qa_D_wikimore/final")]


def match(d, data):
    f = f"{CK}/{d}/qa_eval/{data}.summary.json"
    return json.load(open(f))["metrics"]["match"]["mean"] if os.path.exists(f) else None


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, (title, data, run, col) in zip(axes, TASKS):
    pts = [(0, "qa_D_wikimore/step-700")] + [(s, f"{run}/step-{s}") for s in (16, 80, 160, 240, 352)] + [(475, f"{run}/final")]
    xs, base, ref = zip(*[(x, match(d, data), match(d, data + "_refk10")) for x, d in pts])
    wx, wb, wr = zip(*[(x, match(d, data), match(d, data + "_refk10")) for x, d in WIKI])
    raw = match("uncompressed", data)
    ax.axhline(raw, color=GRAY, lw=0.9, ls=":", zorder=0)
    ax.text(0.01, raw, "raw passage", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=8, color=DARK)
    ax.plot(wx, wb, "-o", color=GRAY, lw=1.6, ms=4, mec="white", mew=0.7, label="more Wiki")
    ax.plot(wx, wr, "--", color=GRAY, lw=1.2, label="more Wiki + refine")
    ax.fill_between(xs, base, ref, color=col, alpha=0.15, lw=0)
    ax.plot(xs, base, "-o", color=col, lw=2, ms=5, mec="white", mew=0.8, alpha=0.6, label="new kind + Wiki")
    ax.plot(xs, ref, "-o", color=col, lw=2, ms=5, mec="white", mew=0.8, label="new kind + Wiki, + refine")
    for k, (x, b, r) in enumerate(zip(xs, base, ref)):
        if k == 0:
            ax.annotate(f"+{100 * (r - b):.1f}", (x, (b + r) / 2), xytext=(-6, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=7.5, color=col)
        else:
            ax.annotate(f"+{100 * (r - b):.1f}", (x, r), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5, color=col)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("training steps after the branch point (step 1050)", fontsize=9)
    ax.set_ylim(min(min(base), min(wb)) - 0.03, raw + 0.04)
    ax.margins(x=0.14)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axes[0].set_ylabel("acc.", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, ["more Wiki", "more Wiki + refine", "new kind + Wiki", "new kind + Wiki, + refine"], fontsize=8,
           frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/wiki_vs_hybrid.{ext}", dpi=200, bbox_inches="tight")
