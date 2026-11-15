"""Refinement gain along one long Wiki-only QA run (Qwen3.5-4B, setup D, K=10, match on qca_test 1000):
qa_D_distill_from1400 (pisco_qca_train, steps 0-350, init recon/step-1400) continued by qa_D_wikimore (wiki_more,
1175 more steps). Numbers from ckpt/Qwen3.5-4B_Qwen3.5-4B/<run>/<step>/qa_eval/*.summary.json.
out: paper/figs/refine_wiki_long.pdf (+ .png)
"""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

CK = "ckpt/Qwen3.5-4B_Qwen3.5-4B"
PTS = [(70, f"{CK}/qa_D_distill_from1400/step-70"), (210, f"{CK}/qa_D_distill_from1400/step-210"), (350, f"{CK}/qa_D_distill_from1400/final")] + \
      [(350 + s, f"{CK}/qa_D_wikimore/step-{s}") for s in (350, 700, 1050)] + [(350 + 1175, f"{CK}/qa_D_wikimore/final")]


def match(d, data):
    return json.load(open(f"{d}/qa_eval/{data}.summary.json"))["metrics"]["match"]["mean"]


xs = [x for x, _ in PTS]
base = [match(d, "qca_test") for _, d in PTS]
ref = [match(d, "qca_test_refk10") for _, d in PTS]
print([(x, round(b, 3), round(r, 3), round(100 * (r - b), 1)) for x, b, r in zip(xs, base, ref)])

fig, ax = plt.subplots(figsize=(4.6, 2.9))
ax.axvline(350, color="#b5b4ad", lw=0.8, ls="--", zorder=0)
ax.text(355, 0.672, " + 150k unused questions", fontsize=7, color="#52514e", va="bottom")
ax.fill_between(xs, base, ref, color="#2a78d6", alpha=0.15, lw=0)
ax.plot(xs, base, "-o", color="#8a8984", lw=2, ms=5, mec="white", mew=0.8, label="compressed")
ax.plot(xs, ref, "-o", color="#2a78d6", lw=2, ms=5, mec="white", mew=0.8, label="+ refine (K=10)")
for i in (0, len(xs) - 1):
    ax.annotate(f"+{100 * (ref[i] - base[i]):.1f}", (xs[i], (base[i] + ref[i]) / 2), xytext=(-7 if i == 0 else 7, 0),
                textcoords="offset points", ha="right" if i == 0 else "left", va="center", fontsize=8, color="#1e5aa0")
ax.margins(x=0.12)
ax.set_title("Wiki, one long QA training run", fontsize=9)
ax.set_xlabel("QA training step", fontsize=8)
ax.set_ylabel("Match", fontsize=8)
ax.tick_params(labelsize=7)
ax.grid(axis="y", color="#e6e5df", lw=0.6)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
ax.legend(fontsize=7, frameon=False, loc="lower right")
fig.tight_layout()
for ext in ("pdf", "png"):
    fig.savefig(f"paper/figs/refine_wiki_long.{ext}", dpi=200, bbox_inches="tight")
