"""Plot train loss and val loss of several CompressRAG runs on a common (global) step axis.

usage (ragtrain env):
  python scripts/plot_train.py --out fig/recon_wiki_vs_mix.png \
      --run "Wikipedia only|ckpt/Qwen3.5-4B_Qwen3.5-4B/recon|0|Wikipedia val" \
      --run "Wikipedia + FineFineWeb|ckpt/Qwen3.5-4B_Qwen3.5-4B/recon_mix_from1050|1050|mixed val" \
      --xmin 1000 --mark 1050 --mark 1400
--run: "label|run dir|step offset|val set name"   (offset = global step of the run's step 0)
"""
import argparse
import glob
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

# reference palette (dataviz skill, light mode): categorical slots 1-2, surface, ink, hairline grid
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1"


def scalars(run_dir, tag):
    ea = EventAccumulator(sorted(glob.glob(os.path.join(run_dir, "runs", "*")))[-1])
    ea.Reload()
    return [(e.step, e.value) for e in ea.Scalars(tag)] if tag in ea.Tags()["scalars"] else []


def style(ax, title, ylabel):
    ax.set_facecolor(SURFACE)
    ax.set_title(title, loc="left", color=INK, fontsize=12, pad=10)
    ax.set_xlabel("global step", color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--xmin", type=float, default=None)
    ap.add_argument("--mark", type=int, action="append", default=[], help="vertical reference step")
    args = ap.parse_args()

    runs = []
    for spec in args.run:
        label, path, offset, val_name = spec.split("|")
        off = int(offset)
        shift = lambda pts: [(s + off, v) for s, v in pts if args.xmin is None or s + off >= args.xmin]
        runs.append((label, val_name, shift(scalars(path, "train/loss")), shift(scalars(path, "eval/loss"))))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), facecolor=SURFACE)
    for ax, k, title in ((axes[0], 2, "Train loss"), (axes[1], 3, "Val loss (each run on its own val set)")):
        style(ax, title, "loss")
        for i, run in enumerate(runs):
            pts = run[k]
            if not pts:
                continue
            xs, ys = zip(*pts)
            label = run[0] if k == 2 else f"{run[0]} ({run[1]})"
            ax.plot(xs, ys, color=SERIES[i], linewidth=2, solid_capstyle="round", label=label,
                    marker="o" if k == 3 else None, markersize=8, markeredgecolor=SURFACE, markeredgewidth=2)
            ax.annotate(f"{ys[-1]:.3f}", (xs[-1], ys[-1]), xytext=(6, 0), textcoords="offset points",
                        color=INK2, fontsize=9, va="center")
        for m in args.mark:
            ax.axvline(m, color=INK2, linewidth=1, alpha=0.5)
            ax.annotate(f"step {m}", (m, 0), xycoords=("data", "axes fraction"), xytext=(3, 4),
                        textcoords="offset points", color=INK2, fontsize=8)
        ax.legend(frameon=False, labelcolor=INK, fontsize=9, loc="upper right")
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    fig.savefig(args.out, dpi=150, facecolor=SURFACE)
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
