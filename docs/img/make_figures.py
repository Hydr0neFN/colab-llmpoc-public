#!/usr/bin/env python3
"""Draw the README figure of colab-llmpoc from figures.json (same folder).

Usage: python docs/img/make_figures.py      (needs matplotlib)
This repo has no measured results; the figure shows what each script measures.
"""
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
D = json.loads((HERE / "figures.json").read_text())

# Palette. OURS = our build in every chart of every repo; STOCK = upstream / CPU / baseline. No other orange or red.
OURS, OURS_LIGHT, OURS_PALE = "#f47230", "#f9a77e", "#fcd3be"
STOCK, STOCK_DARK = "#8c8c8c", "#555555"
BLUE, SKY, GREEN, PURPLE = "#0072b2", "#56b4e9", "#009e73", "#cc79a7"
INK, MUTED = "#222222", "#666666"
plt.rcParams.update({"font.size": 11, "figure.dpi": 150, "savefig.dpi": 150, "text.color": INK,
                     "font.family": "DejaVu Sans"})


def box(ax, x, y, w, h, fc, text, fs=10, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.06", fc=fc, ec="#777777", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, fontweight="bold" if bold else "normal")


def benchmark_grid():
    g, k3, k9 = D["grid"], D["k3"], D["k9"]
    fig, ax = plt.subplots(figsize=(10, 6.1))
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.1)
    ax.axis("off")

    ax.text(0.0, 5.9, g["title"], fontsize=11.5, fontweight="bold", va="center")
    cw, ch, x0, y0 = 1.55, 0.6, 1.45, 3.1
    for j, c in enumerate(g["columns"]):
        box(ax, x0 + j * (cw + 0.1), y0 + 3 * (ch + 0.1), cw, 0.5, "#eeeeee", c, fs=9.5)
    for i, r in enumerate(g["rows"]):
        y = y0 + (2 - i) * (ch + 0.1)
        box(ax, 0.0, y, 1.35, ch, "#eeeeee", r, fs=9.5)
        for j in range(3):
            box(ax, x0 + j * (cw + 0.1), y, cw, ch, "#cfe6f5", " / ".join(g["prompt_sets"]), fs=9)
    ax.text(x0, y0 - 0.2, "each cell: the fixed prompts of prompts.json (" + ", ".join(g["prompt_sets"]) + "), sent by loadgen.py",
            fontsize=8.5, color=MUTED, va="center")

    # k3 and k9 blocks
    ax.text(0.0, 2.2, k3["title"], fontsize=11.5, fontweight="bold", va="center")
    for j, lv in enumerate(k3["levels"]):
        box(ax, 0.0 + j * 1.65, 1.5, 1.55, 0.5, "#efd9e6", lv, fs=9.5)
    box(ax, 0.0, 0.8, 4.9, 0.5, "#eeeeee", "tasks: " + ", ".join(k3["tasks"]), fs=9.5)
    ax.text(0.0, 0.5, "measures: " + k3["metrics"], fontsize=9, color=MUTED, va="center")

    ax.text(5.4, 2.2, k9["title"], fontsize=11.5, fontweight="bold", va="center")
    for j, lv in enumerate(k9["levels"]):
        w = 1.9 if j == 0 else 1.15
        xx = 5.4 + (0 if j == 0 else 1.9 + 0.1 + (j - 1) * 1.25)
        box(ax, xx, 1.5, w, 0.5, "#dcefe4" if j else "#d9d9d9", lv.replace(" (", "\n("), fs=9)
    box(ax, 5.4, 0.8, 4.4, 0.5, "#eeeeee", "each quant compared with the reference", fs=9.5)
    ax.text(5.4, 0.5, "measures: " + k9["metrics"], fontsize=9, color=MUTED, va="center")

    fig.text(0.01, 0.0, "Source: README.md and the docstrings of the scripts. Design of the benchmarks; this repo holds no results.",
             fontsize=8.5, color=MUTED, ha="left", va="top")
    fig.savefig(HERE / "benchmark-grid.png", bbox_inches="tight", pad_inches=0.2, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    benchmark_grid()
