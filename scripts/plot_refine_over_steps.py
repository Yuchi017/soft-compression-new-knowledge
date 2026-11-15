"""Refinement gain across continued QA training (Qwen3.5-4B, setup D, K=10, match). Step 0 = qa_D_distill_from1400/final
(the init of both runs). Wiki: qa_D_wikimore on qca_test (1000); Swap: newdata_swap_mix20580_D on swap2_sub (1000).
Numbers from ckpt/Qwen3.5-4B_Qwen3.5-4B/<run>/<step>/qa_eval/*.summary.json. out: paper/figs/refine_over_steps.pdf (+ .png)
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
INIT = f"{CK}/qa_D_distill_from1400/final"
RUNS = [("Wiki (QCA test)", "qa_D_wikimore", "qca_test", [350, 700, 1050], 1175),
        ("Swap (Swap-Sub)", "newdata_swap_mix20580_D", "swap2_sub", [16, 80, 160, 240, 320], 644)]


def match(d, data):
    return json.load(open(f"{d}/qa_eval/{data}.summary.json"))["metrics"]["match"]["mean"]


fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.9))
for ax, (title, run, data, steps, last) in zip(axes, RUNS):
    dirs = [INIT] + [f"{CK}/{run}/step-{s}" for s in steps] + [f"{CK}/{run}/final"]
    xs = [0] + steps + [last]
    base = [match(d, data) for d in dirs]
    ref = [match(d, data + "_refk10") for d in dirs]
    ax.fill_between(xs, base, ref, color="#2a78d6", alpha=0.15, lw=0)
    ax.plot(xs, base, "-o", color="#8a8984", lw=2, ms=5, mec="white", mew=0.8, label="compressed")
    ax.plot(xs, ref, "-o", color="#2a78d6", lw=2, ms=5, mec="white", mew=0.8, label="+ refine (K=10)")
    for i in (0, len(xs) - 1):
        ax.annotate(f"+{100 * (ref[i] - base[i]):.1f}", (xs[i], (base[i] + ref[i]) / 2), xytext=(-7 if i == 0 else 7, 0),
                    textcoords="offset points", ha="right" if i == 0 else "left", va="center", fontsize=8, color="#1e5aa0")
    ax.margins(x=0.12)
    ax.set_title(title, fontsize=9)
    ax.set_xlabel("continued QA training step", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.grid(axis="y", color="#e6e5df", lw=0.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    print(title, [(x, round(b, 3), round(r, 3), round(100 * (r - b), 1)) for x, b, r in zip(xs, base, ref)])
axes[0].set_ylabel("Match", fontsize=8)
axes[0].legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/refine_over_steps.{ext}", dpi=200, bbox_inches="tight")
