"""PISCO continued training in the style of scripts/plot_branch.py (BERGEN metric, refinement lr 3e-2, K=10):
naver/pisco-mistral trained 475 more steps on new-kind questions mixed 1:1 with PISCO's own training questions
(color; shaded = refinement's gain, numbers = gain) or on PISCO's own questions only (gray; solid = compressed,
dashed = refined). Step 0 = the released PISCO (results/pisco_gold/*_lr3e-2_k10). Dotted: the raw passage.
usage: python scripts/plot_pisco_cont.py      out: paper/figs/pisco_cont.pdf (+ .png)
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

R = "results/pisco_cont"
GRAY, DARK = "#8a8984", "#52514e"
TASKS = [("Swap-Sub", "swap", "swap_mix", "#c2571a"), ("Web QA", "webqa", "webqa_mix", "#2a78d6")]
STEPS = [(16, "step-16"), (80, "step-80"), (160, "step-160"), (240, "step-240"), (352, "step-352"), (475, "final")]


def m(path):
    d = json.load(open(path))["metrics"]
    return d["pisco_bergen"], d["pisco_ref_bergen"]


fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, (title, data, run, col) in zip(axes, TASKS):
    b0 = m(f"results/pisco_gold/{data}_lr3e-2_k10.summary.json")
    raw = json.load(open(f"results/pisco_gold/{data}_k50.summary.json"))["metrics"]["upper_bergen"]
    xs = [0] + [x for x, _ in STEPS]
    new = [b0] + [m(f"{R}/{run}_{s}_{data}.summary.json") for _, s in STEPS]
    ctl = [b0] + [m(f"{R}/pisco_only_{s}_{data}.summary.json") for _, s in STEPS]
    base, ref = zip(*new); cb, cr = zip(*ctl)
    ax.axhline(raw, color=GRAY, lw=0.9, ls=":", zorder=0)
    ax.text(0.99, raw, "raw passage", transform=ax.get_yaxis_transform(), ha="right", va="top", fontsize=8, color=DARK)
    ax.plot(xs, cb, "-o", color=GRAY, lw=1.6, ms=4, mec="white", mew=0.7)
    ax.plot(xs, cr, "--", color=GRAY, lw=1.2)
    ax.fill_between(xs, base, ref, color=col, alpha=0.15, lw=0)
    ax.plot(xs, base, "-o", color=col, lw=2, ms=5, mec="white", mew=0.8, alpha=0.6)
    ax.plot(xs, ref, "-o", color=col, lw=2, ms=5, mec="white", mew=0.8)
    for k, (x, b, r) in enumerate(zip(xs, base, ref)):
        if k == 0:
            ax.annotate(f"+{100 * (r - b):.1f}", (x, (b + r) / 2), xytext=(-6, 0), textcoords="offset points", ha="right",
                        va="center", fontsize=7.5, color=col)
        else:
            ax.annotate(f"+{100 * (r - b):.1f}", (x, r), xytext=(0, 5), textcoords="offset points", ha="center",
                        va="bottom", fontsize=7.5, color=col, bbox=dict(fc="white", ec="none", pad=0.4, alpha=0.85))
    ax.set_title(f"PISCO, {title}", fontsize=10)
    ax.set_xlabel("continued-training steps", fontsize=9)
    ax.set_ylim(min(min(base), min(cb)) - 0.03, max(raw, max(ref)) + 0.04)
    ax.margins(x=0.14)
    ax.tick_params(labelsize=8)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s_ in ("top", "right"):
        ax.spines[s_].set_visible(False)
axes[0].set_ylabel("BERGEN accuracy", fontsize=9)
h, l = axes[0].get_legend_handles_labels()
fig.legend(axes[0].get_lines()[1:5], ["PISCO data only", "PISCO data only + refine", "new kind + PISCO data",
           "new kind + PISCO data, + refine"], fontsize=8, frameon=False, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.04))
fig.tight_layout(rect=(0, 0.06, 1, 1))
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/pisco_cont.{ext}", dpi=200, bbox_inches="tight")
print("saved")
