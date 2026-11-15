"""Two figures for the "more familiar training vs. new-data training" analysis (Qwen3.5-4B, PISCO-like = setup D,
K=10 refinement through the original generator, match). Total-step numbering of the long Wiki-only QA run:
0-350 = qa_D_distill_from1400 (45k questions), 350-1525 = qa_D_wikimore (150k more), 128 questions per step.

1. paper/figs/wiki_trunk.pdf: the Wiki-only run evaluated on Wiki, Swap-Sub and Web QA, compressed and refined
   (three pairs; shaded = room recovered by refinement).
2. paper/figs/wiki_vs_hybrid.pdf: from total step 1050 (qa_D_wikimore/step-700), continuing on Wiki (the trunk) vs
   switching to mixed new-data training for the same 475 steps (branch700_{swap,webqa}_D, 64 new questions per step);
   one panel per task; dashed = the mixed-trained model refined. Missing points are skipped.
Numbers from ckpt/Qwen3.5-4B_Qwen3.5-4B/<run>/<ckpt>/qa_eval/*.summary.json.
usage (ragtrain env): python scripts/plot_wiki_trunk.py
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
TRUNK = [(70, "qa_D_distill_from1400/step-70"), (210, "qa_D_distill_from1400/step-210"),
         (350, "qa_D_distill_from1400/final"), (700, "qa_D_wikimore/step-350"), (1050, "qa_D_wikimore/step-700"),
         (1400, "qa_D_wikimore/step-1050"), (1525, "qa_D_wikimore/final")]
SETS = [("Wiki", "qca_test", "#5b5a56"), ("Swap-Sub", "swap2_sub", "#c2571a"), ("Web QA", "webqa2n1000", "#2a78d6")]
# Fresh (fresh1000) is evaluated at every trunk checkpoint too; it tracks Web QA and is reported in the text
# (2026-11-13: dropped from the figure). FRESH=1 adds it back.
if os.environ.get("FRESH"):
    SETS.append(("Fresh", "fresh1000", "#2e8b57"))


def match(d, data):
    f = f"{CK}/{d}/qa_eval/{data}.summary.json"
    return json.load(open(f))["metrics"]["match"]["mean"] if os.path.exists(f) else None


def style(ax):
    ax.tick_params(labelsize=7.5)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


# ---- figure 1: the Wiki-only trunk on three sets -------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.75))
ax.axvline(350, color="#b5b4ad", lw=0.8, ls="--", zorder=0)
for name, data, col in SETS:
    pts = [(x, match(d, data), match(d, data + "_refk10")) for x, d in TRUNK]
    pts = [p for p in pts if p[1] is not None and p[2] is not None]
    if not pts:
        continue
    xs, base, ref = zip(*pts)
    ax.fill_between(xs, base, ref, color=col, alpha=0.14, lw=0)
    ax.plot(xs, base, "-o", color=col, lw=1.6, ms=3.5, mec="white", mew=0.6, alpha=0.55)
    ax.plot(xs, ref, "-o", color=col, lw=1.8, ms=3.5, mec="white", mew=0.6, label=name)
    dy = {"Web QA": 5, "Fresh": -5}.get(name, 0) if len(SETS) > 3 else 0  # Web QA and Fresh lie close together: keep their numbers apart
    ax.annotate(f"+{100 * (ref[-1] - base[-1]):.1f}", (xs[-1], (base[-1] + ref[-1]) / 2), xytext=(6, dy),
                textcoords="offset points", ha="left", va="center", fontsize=7.5, color=col)
    ax.annotate(f"+{100 * (ref[0] - base[0]):.1f}", (xs[0], (base[0] + ref[0]) / 2), xytext=(-6, dy),
                textcoords="offset points", ha="right", va="center", fontsize=7.5, color=col)
    print(name, [(x, round(b, 3), round(r, 3)) for x, b, r in pts])
ax.set_xlabel("Wiki-only QA training step (128 questions / step)", fontsize=8)
ax.set_ylabel("acc.", fontsize=8)
ax.set_xlim(-360, 1790)
style(ax)
ax.legend(fontsize=7.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=len(SETS))
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/wiki_trunk.{ext}", dpi=200, bbox_inches="tight")
plt.close(fig)

# ---- figure 2: Wiki-only vs mixed training from total step 1050 ------------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, (name, data, col), run in zip(axes, SETS[1:], ("branch700_swap_D", "branch700_webqa_D")):
    tr = [(x, match(d, data)) for x, d in TRUNK if x >= 1050]
    tr = [p for p in tr if p[1] is not None]
    trr = [(x, match(d, data + "_refk10")) for x, d in TRUNK if x >= 1050]
    trr = [p for p in trr if p[1] is not None]
    br = [(1050, match("qa_D_wikimore/step-700", data), match("qa_D_wikimore/step-700", data + "_refk10"))]
    for s in (16, 80, 160, 240, 352):
        br.append((1050 + s, match(f"{run}/step-{s}", data), match(f"{run}/step-{s}", data + "_refk10")))
    br.append((1525, match(f"{run}/final", data), match(f"{run}/final", data + "_refk10")))
    br = [p for p in br if p[1] is not None]
    if tr:
        ax.plot(*zip(*tr), "-o", color="#8a8984", lw=2, ms=5, mec="white", mew=0.8, label="continue on Wiki")
    if trr:
        ax.plot(*zip(*trr), "--", color="#8a8984", lw=1.3, alpha=0.8, label="Wiki + refine")
    if len(br) > 1:
        bx, bb, brf = zip(*br)
        ax.plot(bx, bb, "-o", color=col, lw=2, ms=5, mec="white", mew=0.8, label="switch to mixed new data")
        rp = [(x, r) for x, r in zip(bx, brf) if r is not None]
        if rp:
            ax.plot(*zip(*rp), "--", color=col, lw=1.3, alpha=0.8, label="mixed + refine")
    else:
        ax.text(0.5, 0.5, "mixed-training branch pending", transform=ax.transAxes, ha="center", fontsize=8,
                color="#9a9890", style="italic")
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("total QA training step (branch at step 1050)", fontsize=8)
    style(ax)
    print(name, "trunk", tr, "branch", br)
axes[0].set_ylabel("acc.", fontsize=8)
for ax in axes:
    h, l = ax.get_legend_handles_labels()
    l = [x.replace("switch to mixed new data", "switch to mixed new data") for x in l]
    ax.legend(h, l, fontsize=6.5, frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/wiki_vs_hybrid.{ext}", dpi=200, bbox_inches="tight")
