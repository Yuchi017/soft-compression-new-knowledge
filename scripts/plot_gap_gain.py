"""Refinement gain vs the gap the compressed passage leaves to the raw passage, across our models (Qwen3.5-4B /
Llama-3.2-3B; Frozen-Gen, Frozen-Comp, Joint; K=10), PISCO (Mistral-7B; one passage lr 3e-2 K=10, five passages / BERGEN K=50), xRAG (Mistral-7B; lr 3, K=20) and
ICAE (Mistral-7B, four passages; lr 1e-2, K=20).
Each point compares a system with itself: gap = raw - compressed, gain = refined - compressed (same generator,
same metric; ours: match, PISCO / xRAG: BERGEN). Numbers from tab:main, results/pisco_bergen, results/pisco_gold,
results/xrag_bergen, results/xrag_gold (incl. Fresh: fresh_k50, fresh_lr3_k20). out: paper/figs/gap_gain.pdf (+ .png)
"""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"pdf.fonttype": 42, "ps.fonttype": 42})

# (system, dataset, raw, compressed, refined, conflict/off-distribution?)
OURS = {  # tab:main (Wiki, Swap-Sub, Web QA), tab:fresh (Fresh)
    "Qwen FG": [(.872, .755, .778), (.671, .387, .515), (.915, .499, .571), (.894, .478, .575)],
    "Qwen FC": [(.872, .687, .715), (.671, .210, .287), (.915, .432, .494), (.894, .427, .510)],
    "Qwen Joint": [(.872, .761, .785), (.671, .370, .442), (.915, .573, .617), (.894, .539, .604)],
    "Llama FG": [(.860, .712, .768), (.649, .209, .424), (.867, .428, .549), (.906, .392, .544)],
    "Llama FC": [(.860, .643, .697), (.649, .079, .174), (.867, .355, .438), (.906, .318, .457)],
    "Llama Joint": [(.860, .726, .755), (.649, .212, .440), (.867, .461, .582), (.906, .385, .540)],
}
pts = []
for m, rows in OURS.items():
    for ds, (r, c, f) in zip(("Wiki", "Swap", "Web QA", "Fresh"), rows):
        pts.append(("Ours", f"{m} {ds}", r, c, f, ds != "Wiki"))
for ds, r, c, f, off in [("NQ", .660, .636, .631, 0), ("TQA", .889, .888, .879, 0), ("HQA", .518, .490, .480, 0),
                         ("ASQA", .729, .719, .709, 0), ("PopQA", .655, .629, .623, 0),
                         ("Swap", .632, .363, .493, 1), ("NQ-Swap", .602, .346, .493, 1), ("Web QA", .843, .601, .642, 1), ("Fresh", .872, .588, .648, 1)]:
    pts.append(("PISCO", ds, r, c, f, bool(off)))
for ds, r, c, f, off in [("NQ", .407, .364, .346, 0), ("TQA", .780, .791, .748, 0), ("HQA", .394, .304, .297, 0),
                         ("ASQA", .460, .398, .393, 0), ("PopQA", .507, .343, .385, 0),
                         ("Swap", .551, .005, .124, 1), ("NQ-Swap", .569, .015, .211, 1), ("Web QA", .795, .246, .361, 1), ("Fresh", .821, .152, .302, 1)]:
    pts.append(("xRAG", ds, r, c, f, bool(off)))
for ds, r, c, f, off in [("Swap-Org", .899, .631, .671, 0), ("Swap", .537, .176, .259, 1), ("NQ-Swap", .361, .177, .242, 1),
                         ("Web QA", .848, .457, .527, 1), ("Fresh", .905, .415, .499, 1)]:  # results/icae/*_lr1e-2_k20
    pts.append(("ICAE", ds, r, c, f, bool(off)))

COL = {"Ours": "#2a78d6", "PISCO": "#eb6834", "xRAG": "#1baf7a", "ICAE": "#7b5cc4"}
fig, ax = plt.subplots(figsize=(3.35, 3.0))
ax.axhline(0, color="#b5b4ad", lw=0.8, zorder=0)
ax.plot([0, .7], [0, .7], ls="--", color="#b5b4ad", lw=0.8, zorder=0)
ax.text(.17, .20, "full recovery", rotation=50, color="#52514e", fontsize=7)
for sysname, col in COL.items():
    for off, mk in ((False, "o"), (True, "^")):
        sel = [p for p in pts if p[0] == sysname and p[5] == off]
        ax.scatter([p[2] - p[3] for p in sel], [p[4] - p[3] for p in sel], s=24, marker=mk, color=col,
                   edgecolor="white", linewidth=0.8, zorder=3)
# label positions in data coordinates; crowded points get a thin leader line into the empty lower band
lab = {("PISCO", "Swap"): (.325, .148), ("PISCO", "NQ-Swap"): (.300, .182), ("PISCO", "Web QA"): (.255, -.012),
       ("PISCO", "Fresh"): (.385, .012), ("PISCO", "TQA"): (.060, -.022), ("xRAG", "TQA"): (.040, -.054),
       ("xRAG", "PopQA"): (.150, -.038), ("xRAG", "Web QA"): (.585, .095), ("xRAG", "NQ-Swap"): (.585, .200),
       ("xRAG", "Swap"): (.585, .128), ("xRAG", "Fresh"): (.600, .165)}
for p in pts:
    if (p[0], p[1]) in lab:
        ax.annotate(f"{p[0]} {p[1]}", (p[2] - p[3], p[4] - p[3]), xytext=lab[(p[0], p[1])], textcoords="data",
                    fontsize=6.5, color="#52514e", va="center",
                    arrowprops=dict(arrowstyle="-", color="#b5b4ad", lw=0.6, shrinkA=1, shrinkB=3))
from matplotlib.lines import Line2D
h = [Line2D([], [], ls="", marker="o", color=c, label=s) for s, c in COL.items()]
h += [Line2D([], [], ls="", marker="o", color="#8a8984", label="Wikipedia QA"),
      Line2D([], [], ls="", marker="^", color="#8a8984", label="update / conflict / web")]
ax.legend(handles=h, fontsize=6.8, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
          handletextpad=0.1, columnspacing=0.8, labelspacing=0.3, borderaxespad=0.2)
ax.set_xlabel("gap to raw passage (acc.)", fontsize=8)
ax.set_ylabel("refinement gain (acc.)", fontsize=8)
ax.set_xlim(-.05, .72); ax.set_ylim(-.06, .25)
ax.tick_params(labelsize=7.5)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.tight_layout()
for ext in ("pdf", "png"):
    for d in ("paper/figs", "paper_aaai_frontier/figs"):
        fig.savefig(f"{d}/gap_gain.{ext}", dpi=200)
import statistics
g = [p[2] - p[3] for p in pts]; y = [p[4] - p[3] for p in pts]
print("n", len(pts), "pearson r", round(statistics.correlation(g, y), 3))
for name in COL:
    sel = [p for p in pts if p[0] == name]
    print(name, round(statistics.correlation([p[2] - p[3] for p in sel], [p[4] - p[3] for p in sel]), 3),
          "recovered %", [f"{p[1]}:{(p[4]-p[3])/(p[2]-p[3])*100:.0f}" for p in sel if p[2] - p[3] > .05])
