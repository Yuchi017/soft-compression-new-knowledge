"""Training on more labeled data of the new kind, with and without refinement (Qwen3.5-4B, PISCO-like = setup D,
K=10, match). One run per task, new questions mixed 1:1 with original Wiki questions, 64 new questions per step;
points are checkpoints of that run (x = new questions seen, counting the second epoch's repeats), step 0 =
qa_D_distill_from1400/final. Swap: newdata_swap_mix20580_D on swap2_sub; Web QA: newdata_webqa_mixbig_D on
webqa2n1000 (drawn when its evaluations exist, otherwise a placeholder panel). Dotted: the raw passage.
Numbers from ckpt/Qwen3.5-4B_Qwen3.5-4B/<run>/<step>/qa_eval/*.summary.json.
usage (ragtrain env): python scripts/plot_newdata_scale.py      out: paper/figs/newdata_scale.pdf (+ .png)
"""
import glob
import json
import os
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
INIT = f"{CK}/qa_D_distill_from1400/final"
RAW = f"{CK}/uncompressed"
TASKS = [("Swap-Sub", "newdata_swap_mix20580_D", "swap2_sub"), ("Web QA", "newdata_webqa_mixbig_D", "webqa2n1000")]
GRAY, BLUE, DARK = "#8a8984", "#2a78d6", "#1e5aa0"


def match(d, data):
    f = f"{d}/qa_eval/{data}.summary.json"
    return json.load(open(f))["metrics"]["match"]["mean"] if os.path.exists(f) else None


def points(run, data):
    """(new questions seen in k, compressed, refined) for every evaluated checkpoint of the run"""
    out = [(0.0, match(INIT, data), match(INIT, data + "_refk10"))]
    steps = sorted(int(re.search(r"step-(\d+)$", d).group(1)) for d in glob.glob(f"{CK}/{run}/step-*")
                   if os.path.exists(f"{d}/qa_eval/{data}_refk10.summary.json"))
    for s in steps:
        d = f"{CK}/{run}/step-{s}"
        out.append((s * 64 / 1000, match(d, data), match(d, data + "_refk10")))
    fin = f"{CK}/{run}/final"
    if match(fin, data + "_refk10") is not None:
        args = json.load(open(f"{fin}/train_args.json")) if os.path.exists(f"{fin}/train_args.json") else {}
        last = args.get("max_steps") or (steps[-1] * 2 if steps else 0)
        out.append((last * 64 / 1000, match(fin, data), match(fin, data + "_refk10")))
    return out


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, (title, run, data) in zip(axes, TASKS):
    pts = points(run, data)
    raw = match(RAW, data)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("labeled new questions seen (thousands)", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if raw is not None:
        ax.axhline(raw, color=GRAY, lw=0.9, ls=":", zorder=0)
        ax.text(0.01, raw, "raw passage", transform=ax.get_yaxis_transform(), ha="left", va="bottom", fontsize=7,
                color="#52514e")
    if len(pts) < 3:  # training not evaluated yet: placeholder
        b0, r0 = pts[0][1], pts[0][2]
        ax.plot([0], [b0], "o", color=GRAY, ms=5, mec="white", mew=0.8)
        ax.plot([0], [r0], "o", color=BLUE, ms=5, mec="white", mew=0.8)
        ax.set_xlim(-2, 40)
        ax.set_ylim(min(b0, r0) - 0.05, (raw or r0) + 0.05)
        ax.text(0.5, 0.45, "training run pending", transform=ax.transAxes, ha="center", va="center", fontsize=8,
                color="#9a9890", style="italic")
        print(title, "pending; step 0:", round(b0, 3), round(r0, 3))
        continue
    xs, base, ref = zip(*pts)
    ax.fill_between(xs, base, ref, color=BLUE, alpha=0.15, lw=0)
    ax.plot(xs, base, "-o", color=GRAY, lw=2, ms=5, mec="white", mew=0.8, label="trained")
    ax.plot(xs, ref, "-o", color=BLUE, lw=2, ms=5, mec="white", mew=0.8, label="trained + refine (K=10)")
    for i in range(1, len(xs)):
        ax.annotate(f"+{100 * (ref[i] - base[i]):.1f}", (xs[i], ref[i]), xytext=(0, 5), textcoords="offset points",
                    ha="center", va="bottom", fontsize=6.5, color=DARK)
    if len(xs) > 2 and xs[-1] > 1.5 * xs[-2]:
        ax.annotate("2nd epoch", (xs[-1], base[-1]), xytext=(0, -11), textcoords="offset points", ha="center",
                    va="top", fontsize=6.5, color="#52514e")
    ax.annotate(f"+{100 * (ref[0] - base[0]):.1f}", (xs[0], (base[0] + ref[0]) / 2), xytext=(-6, 0),
                textcoords="offset points", ha="right", va="center", fontsize=6.5, color=DARK)
    ax.margins(x=0.08)
    lo = min(base) - 0.04
    ax.set_ylim(lo, max(max(ref), raw or 0) + 0.05)
    print(title, [(round(x, 1), round(b, 3), round(r, 3), round(100 * (r - b), 1)) for x, b, r in pts])
axes[0].set_ylabel("Match", fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/newdata_scale.{ext}", dpi=200, bbox_inches="tight")
