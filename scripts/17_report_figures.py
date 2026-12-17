"""Figures for the written report and the slides.

Reads only finished result files (results/*.json, *.csv) and, for the neighbour figure, the TRAINING rows of the
16x16 label table. No test row is read here: test numbers come from results/final_test.json, written once by
scripts/15_final_test.py.

Writes PNG files to report/figures/.
"""
import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Circle, Rectangle

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "report" / "figures"
DATA = Path(os.environ.get("DRISING_DATA", ROOT / "data"))

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#9aa0a6"
MODEL = {"independent": ("Independent (J = 0)", BLUE, "o", "-"),
         "spatial": ("Spatial (J = 0.1)", ORANGE, "s", "--"),
         "xgboost": ("XGBoost", GREEN, "^", "-.")}
GRIDS = [6, 8, 10, 12, 16, 20, 24]


def clean(ax):
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=MUTED, labelsize=9)


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=200, facecolor="white")
    plt.close(fig)
    print("wrote", OUT / name)


def neighbours():
    """Training rows only: how often a region worsens, by the number of its 8 neighbours that worsened."""
    path = DATA / "processed" / "labelled_g16.parquet"
    df = pd.read_parquet(path, columns=["key", "row", "col", "valid", "split", "z"])
    df = df[df.split == "train"]                      # the other splits are dropped before anything is computed
    g = 16
    count = np.zeros(9)
    worse = np.zeros(9)
    for _, eye in df.groupby("key"):
        z = np.zeros((g + 2, g + 2))
        v = np.zeros((g + 2, g + 2), bool)
        z[eye.row.to_numpy() + 1, eye.col.to_numpy() + 1] = eye.z.to_numpy() * eye.valid.to_numpy()
        v[eye.row.to_numpy() + 1, eye.col.to_numpy() + 1] = eye.valid.to_numpy()
        n = sum(z[1 + a:g + 1 + a, 1 + b:g + 1 + b] for a in (-1, 0, 1) for b in (-1, 0, 1) if (a, b) != (0, 0))
        zi, vi = z[1:-1, 1:-1], v[1:-1, 1:-1]
        for k in range(9):
            m = vi & (n == k)
            count[k] += m.sum()
            worse[k] += zi[m].sum()
    rate = np.array([worse[0] / count[0], worse[1] / count[1], worse[2] / count[2], worse[3] / count[3],
                     worse[4:].sum() / count[4:].sum()])
    ns = [int(count[0]), int(count[1]), int(count[2]), int(count[3]), int(count[4:].sum())]
    names = ["0", "1", "2", "3", "4 or more"]
    labels = [f"{a}\nn = {n:,}" for a, n in zip(names, ns)]
    fig, ax = plt.subplots(figsize=(6.4, 3.9))
    bars = ax.bar(labels, 100 * rate, color=BLUE, width=0.62)
    for b, r, n in zip(bars, rate, ns):
        ax.text(b.get_x() + b.get_width() / 2, 100 * r + 1.5, f"{100 * r:.1f}%", ha="center", fontsize=10, color=INK)
    clean(ax)
    ax.grid(axis="x", visible=False)
    ax.set_ylim(0, 100)
    ax.set_ylabel("Regions that worsened (%)", fontsize=9.5, color=MUTED)
    ax.set_xlabel("Number of the 8 neighbouring regions that worsened", fontsize=9.5, color=MUTED, labelpad=8)
    ax.set_title("Worsening clusters: 16×16 grid, training eyes", fontsize=11, color=INK, loc="left")
    fig.tight_layout()
    save(fig, "neighbours.png")
    return dict(zip(names, [round(float(100 * r), 2) for r in rate])), ns


def validation():
    m = pd.read_csv(RES / "model_selection.csv")
    best = m.loc[m.groupby(["grid", "model"]).val_brier.idxmin()].set_index(["grid", "model"])
    x = np.arange(len(GRIDS))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.9))
    ax = axes[0]
    J = [best.loc[(g, "spatial"), "J"] for g in GRIDS]
    ax.plot(x, J, color=ORANGE, marker="s", linestyle="--", linewidth=2, markersize=7, markeredgecolor="white")
    for xi, j in zip(x, J):
        ax.text(xi, j + 0.07, f"{j:.2f}", ha="center", fontsize=9, color=INK)
    clean(ax)
    ax.set_ylim(0, 2.5)
    ax.set_title("Coupling J fitted freely on training eyes", fontsize=11, color=INK, loc="left")
    ax.set_ylabel("Fitted J", fontsize=9.5, color=MUTED)
    ax = axes[1]
    for model, (label, colour, marker, line) in (("independent", ("Independent (J = 0)", BLUE, "o", "-")),
                                                 ("spatial", ("Spatial, J fitted freely", ORANGE, "s", "--"))):
        r = [best.loc[(g, model), "val_brier"] / best.loc[(g, model), "val_brier_ref"] for g in GRIDS]
        ax.plot(x, r, color=colour, marker=marker, linestyle=line, linewidth=2, markersize=7, markeredgecolor="white", label=label)
        if model == "spatial":
            ax.text(x[-1], r[-1] * 1.25, f"{r[-1]:.0f}× worse", ha="right", fontsize=9, color=INK)
    ax.axhline(1, color=MUTED, linewidth=1, linestyle=":")
    ax.text(x[-1], 0.7, "dotted line: guessing the average rate (= 1)", fontsize=8.5, color=MUTED, ha="right")
    ax.set_yscale("log")
    ax.set_yticks([1, 3, 10, 30, 100])
    ax.set_yticklabels(["1", "3", "10", "30", "100"])
    ax.set_ylim(0.5, 200)
    clean(ax)
    ax.minorticks_off()
    ax.set_title("Validation error relative to guessing the average rate", fontsize=11, color=INK, loc="left")
    ax.set_ylabel("Brier score ÷ reference (log scale)", fontsize=9.5, color=MUTED)
    ax.legend(frameon=False, fontsize=9, loc="upper left", bbox_to_anchor=(0.0, 0.92))
    for ax in axes:
        ax.set_xticks(x)
        ax.set_xticklabels([f"{g}×{g}" for g in GRIDS])
        ax.set_xlabel("Grid size", fontsize=9.5, color=MUTED)
    fig.tight_layout()
    save(fig, "validation_free_coupling.png")


def test_figures():
    t = json.loads((RES / "final_test.json").read_text(encoding="utf-8"))["grids"]
    g6 = t["6"]
    names = ["Always-empty map", "Independent (J = 0)", "Spatial (J = 0.1)", "XGBoost"]
    colours = [GREY, BLUE, ORANGE, GREEN]
    all_eyes = [g6["dice_empty"]] + [g6["models"][m]["dice"] for m in MODEL]
    worsened = [0.0] + [g6["models"][m]["dice_worsened_eyes"] for m in MODEL]
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.3), sharey=True)
    for ax, vals, title in ((axes[0], all_eyes, "Dice, all 90 test eyes"), (axes[1], worsened, "Dice, the 44 eyes that worsened")):
        y = np.arange(len(names))[::-1]
        ax.barh(y, vals, color=colours, height=0.6)
        for yi, v in zip(y, vals):
            ax.text(v + 0.015, yi, f"{v:.3f}", va="center", fontsize=10, color=INK)
        clean(ax)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, 1)
        ax.set_yticks(y)
        ax.set_yticklabels(names, fontsize=10, color=INK)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        ax.set_xlabel("Dice (1 = perfect overlap)", fontsize=9.5, color=MUTED)
    fig.suptitle("Final test, 6×6 grid, most probable map", fontsize=12, color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "test_primary.png")

    x = np.arange(len(GRIDS))
    fig, ax = plt.subplots(figsize=(7.4, 4.0))
    for m, (label, colour, marker, line) in MODEL.items():
        s = [100 * t[str(g)]["models"][m]["skill"] for g in GRIDS]
        ax.plot(x, s, color=colour, marker=marker, linestyle=line, linewidth=2, markersize=7, markeredgecolor="white", label=label)
    ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
    clean(ax)
    ax.set_ylim(-0.5, 7)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{g}×{g}" for g in GRIDS])
    ax.set_xlabel("Grid size", fontsize=9.5, color=MUTED)
    ax.set_ylabel("Brier skill (% better than the average rate)", fontsize=9.5, color=MUTED)
    ax.set_title("Test set: probability accuracy by grid size", fontsize=11, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=9.5, loc="upper right")
    ax.text(x[0] + 0.1, 1.6, "The Independent and Spatial lines overlap", fontsize=8.5, color=MUTED, ha="left")
    fig.tight_layout()
    save(fig, "test_skill_by_grid.png")


def all_models():
    """One figure with every tested model (3 kinds x 7 grid sizes) and every headline metric."""
    t = json.loads((RES / "final_test.json").read_text(encoding="utf-8"))["grids"]
    x = np.arange(len(GRIDS))
    ticks = [f"{g}\u00d7{g}" for g in GRIDS]
    fig = plt.figure(figsize=(14.5, 9.6))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.0, 0.82], hspace=0.24, wspace=0.24,
                          left=0.055, right=0.985, top=0.86, bottom=0.03)
    panels = [("dice", "Dice: overlap of predicted and true map", "Dice (1 = perfect)", (0, 1), 1.0),
              ("skill", "Brier skill: probability accuracy", "% better than the average rate", (-0.5, 7), 100.0),
              ("auc_any", "AUC: which eyes worsen at all", "AUC (1 = perfect)", (0.45, 0.80), 1.0)]
    for k, (key, title, ylab, ylim, mult) in enumerate(panels):
        ax = fig.add_subplot(gs[0, k])
        clean(ax)
        for m, (name, col, mk, ls) in MODEL.items():
            ax.plot(x, [mult * t[str(g)]["models"][m][key] for g in GRIDS], color=col, marker=mk, linestyle=ls,
                    linewidth=2, markersize=7, label=name)
        if key == "dice":
            ax.plot(x, [t[str(g)]["dice_empty"] for g in GRIDS], color=GREY, linestyle=":", linewidth=2,
                    marker="D", markersize=5, label="Always-empty map (no model)")
            ax.text(0.5, 0.80, "All 21 models are within 0.01\nof predicting nothing at all",
                    transform=ax.transAxes, ha="center", fontsize=10.5, color=INK)
        if key == "skill":
            ax.axhline(0, color=MUTED, linewidth=1, linestyle=":")
            ax.text(x[-1], 0.15, "0 = no better than the average rate", ha="right", fontsize=9, color=MUTED)
        if key == "auc_any":
            ax.axhline(0.5, color=MUTED, linewidth=1, linestyle=":")
            ax.text(x[-1], 0.507, "0.5 = guessing", ha="right", fontsize=9, color=MUTED)
        ax.set_xticks(x, ticks)
        ax.set_ylim(*ylim)
        ax.set_xlabel("Grid size", fontsize=10, color=MUTED)
        ax.set_ylabel(ylab, fontsize=10, color=MUTED)
        ax.set_title(title, fontsize=12.5, color=INK, loc="left")
        if key == "dice":
            handles, labels = ax.get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 0.925), ncol=4, frameon=False, fontsize=11)
    fig.suptitle("All 21 tested models on the 90 held-out test eyes (53 patients)", fontsize=16, color=INK,
                 x=0.055, ha="left", y=0.975)

    ax = fig.add_subplot(gs[1, :])
    ax.axis("off")
    ax.set_xlim(0, 1), ax.set_ylim(0, 1)
    cols = [0.045, 0.165, 0.250, 0.335, 0.420, 0.545, 0.630, 0.715, 0.840, 0.925, 1.010]
    cols = [c * 0.95 for c in cols]
    heads = ["Grid", "Empty map", "Indep.", "Spatial", "XGBoost", "Indep.", "Spatial", "XGBoost",
             "Indep.", "Spatial", "XGBoost"]
    for (a, b, name) in [(1, 4, "Dice"), (5, 7, "Brier skill"), (8, 10, "AUC")]:
        ax.text((cols[a] + cols[b]) / 2, 0.955, name, ha="center", fontsize=12, color=INK, fontweight="bold")
        ax.plot([cols[a] - 0.035, cols[b] + 0.035], [0.925, 0.925], color=MUTED, linewidth=0.8)
    for c, h in zip(cols, heads):
        ax.text(c, 0.865, h, ha="center", fontsize=10.5, color=MUTED)
    ax.plot([0.0, 1.0], [0.83, 0.83], color=INK, linewidth=0.9)
    for r, g in enumerate(GRIDS):
        y = 0.765 - r * 0.098
        mm = t[str(g)]["models"]
        row = [f"{g}\u00d7{g}", f"{t[str(g)]['dice_empty']:.3f}"]
        row += [f"{mm[m]['dice']:.3f}" for m in MODEL]
        row += [f"{100 * mm[m]['skill']:.1f}%" for m in MODEL]
        row += [f"{mm[m]['auc_any']:.3f}" for m in MODEL]
        if g == 6:
            ax.add_patch(Rectangle((0.0, y - 0.045), 1.0, 0.095, facecolor="#f2f4f7", edgecolor="none"))
        for c, v in zip(cols, row):
            ax.text(c, y, v, ha="center", va="center", fontsize=11.5, color=INK,
                    fontweight="bold" if g == 6 else "normal")
    ax.plot([0.0, 1.0], [0.125, 0.125], color=INK, linewidth=0.9)
    ax.text(0.0, 0.055, "Shaded row: 6\u00d76, the primary analysis. Spatial minus independent Dice = 0.000 at every "
            "grid size. Indep. = independent Ising model (J = 0); Spatial = Ising model with neighbour coupling (J = 0.1).",
            fontsize=9.5, color=MUTED, va="center")
    save(fig, "all_models_metrics.png")


def main():
    rates, ns = neighbours()
    print("neighbour rates (%):", rates, "n:", ns)
    validation()
    test_figures()
    all_models()


if __name__ == "__main__":
    main()
