"""Figure of the pipeline on one real eye: baseline, aligned follow-up, 6x6 regions, labels.

Only TRAINING eyes are read. Data: public dataset usama10/retinal-dr-longitudinal (CC BY-NC 4.0).

Two versions of the same figure:
  pipeline_example.png        with the photographs. The dataset card does not allow raw images to be
                              redistributed, so this file is for local use and is NOT kept in the repository.
  pipeline_example_masks.png  the same eye drawn from the segmentation masks only (derived data).

Usage:
    python 18_example_figure.py --candidates DIR        # candidate eyes, written to DIR
    python 18_example_figure.py --key 01474_1           # photographs version (needs the raw images)
    python 18_example_figure.py --key 01474_1 --masks   # masks-only version
"""
import argparse
import importlib.util
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Rectangle

from drising import data_root, load_protocol
from drising.agents import field_bbox
from drising.registration import read_bgr, rescale_affine, resize_to_width
from drising.segmentation import read_mask, unpack

_spec = importlib.util.spec_from_file_location("seg05", Path(__file__).with_name("05_segment.py"))
_seg05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_seg05)

G = 6
INK, MUTED, ORANGE = "#1f2933", "#5f6a76", "#f47230"
OUT = Path(__file__).resolve().parents[1] / "report" / "figures"


def load_eye(root, cfg, r):
    """Baseline and aligned follow-up at the reference width, plus the grid edges in that frame."""
    ref_w, mask_w = cfg["registration"]["reference_width"], cfg["segmentation"]["mask_width"]
    base = resize_to_width(read_bgr(root / "raw" / r.baseline_path), ref_w)
    follow = resize_to_width(read_bgr(root / "raw" / r.followup_path), ref_w)
    A = np.array(json.loads(r.affine_ref), dtype=np.float64)
    warped = cv2.warpAffine(follow, A, (base.shape[1], base.shape[0]), flags=cv2.INTER_LINEAR, borderValue=0)
    fov = unpack(read_mask(root / "interim" / "masks" / _seg05.mask_name(r.baseline_path)))["fov"]
    r0, r1, c0, c1 = field_bbox(fov)
    k = ref_w / mask_w
    rows = np.linspace(r0, r1, G + 1) * k
    cols = np.linspace(c0, c1, G + 1) * k
    return base[:, :, ::-1], warped[:, :, ::-1], rows, cols


def crop(ax, rows, cols, shape):
    pad = 0.03 * (cols[-1] - cols[0])
    ax.set_xlim(max(cols[0] - pad, 0), min(cols[-1] + pad, shape[1]))
    ax.set_ylim(min(rows[-1] + pad, shape[0]), max(rows[0] - pad, 0))
    ax.set_xticks([]), ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def draw_grid(ax, rows, cols, cells, labels, line="white", ink="white", halo="black"):
    for c in cells.itertuples():
        if not c.valid:
            continue
        x, y = cols[c.col], rows[c.row]
        w, h = cols[c.col + 1] - x, rows[c.row + 1] - y
        ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=line, linewidth=0.9, alpha=0.9))
        if not labels:
            continue
        bad = c.z == 1
        if bad:
            ax.add_patch(Rectangle((x, y), w, h, facecolor=ORANGE, alpha=0.22, edgecolor="none"))
            ax.add_patch(Rectangle((x, y), w, h, fill=False, edgecolor=ORANGE, linewidth=2.8))
        ax.text(x + w / 2, y + h / 2, "1" if bad else "0", ha="center", va="center", color=ink,
                fontsize=15 if bad else 10, fontweight="bold" if bad else "normal", alpha=1.0 if bad else 0.75,
                path_effects=[pe.withStroke(linewidth=2.2, foreground=halo, alpha=0.6)])


def figure(root, cfg, r, cells, path):
    base, warped, rows, cols = load_eye(root, cfg, r)
    titles = ["1. Baseline photograph", "2. Follow-up, aligned\n(two years later)",
              f"3. Cut into regions\n({G}×{G} grid on the baseline)", "4. Label each region\n(shown on the follow-up)"]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.1))
    for k, (ax, img) in enumerate(zip(axes, [base, warped, base, warped])):
        ax.imshow(img)
        crop(ax, rows, cols, img.shape)
        ax.set_title(titles[k], fontsize=13, color=INK)
    draw_grid(axes[2], rows, cols, cells, labels=False)
    draw_grid(axes[3], rows, cols, cells, labels=True)
    n_valid, n_bad = int(cells.valid.sum()), int((cells.valid & (cells.z == 1)).sum())
    axes[2].set_xlabel(f"{n_valid} regions with enough usable retina", fontsize=10.5, color=MUTED)
    axes[3].set_xlabel(f"1 (orange) = worsened: {n_bad} regions\n0 = not worsened", fontsize=10.5, color=MUTED)
    fig.text(0.008, 0.012, "One training eye from the public dataset usama10/retinal-dr-longitudinal (CC BY-NC 4.0).",
             fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.04, 1, 1), w_pad=0.6)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print("wrote", path)


LESION_COLOUR = {"HEM": ("#c0392b", "haemorrhage"), "MA": ("#7b3fa0", "microaneurysm"),
                 "EX": ("#d99a00", "hard exudate"), "CWS": ("#257de0", "cotton-wool spot")}


def _rgb(hex_colour):
    return np.array([int(hex_colour[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)


def render_masks(m, show_vessels):
    """Picture of one unpacked mask: field, vessels and lesions (lesions thickened so they can be seen)."""
    img = np.full(m["fov"].shape + (3,), 255, np.uint8)
    img[m["fov"] > 0] = _rgb("#f3efe6")
    if show_vessels:
        img[m["vessel"] > 0] = _rgb("#b9bdc4")
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    for k, (col, _) in LESION_COLOUR.items():
        img[cv2.dilate(m[k], kernel) > 0] = _rgb(col)
    return img


def figure_masks(root, cfg, r, cells, path):
    ref_w, mask_w = cfg["registration"]["reference_width"], cfg["segmentation"]["mask_width"]
    mb = read_mask(root / "interim" / "masks" / _seg05.mask_name(r.baseline_path))
    mf = read_mask(root / "interim" / "masks" / _seg05.mask_name(r.followup_path))
    A = rescale_affine(np.array(json.loads(r.affine_ref)), ref_w / mask_w, ref_w / mask_w)
    mf = cv2.warpAffine(mf, A, (mb.shape[1], mb.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
    ub, uf = unpack(mb), unpack(mf)
    uf["fov"] = ub["fov"] & uf["fov"]
    r0, r1, c0, c1 = field_bbox(ub["fov"])
    rows, cols = np.linspace(r0, r1, G + 1), np.linspace(c0, c1, G + 1)
    base, follow = render_masks(ub, True), render_masks(uf, False)
    titles = ["1. Baseline: detected vessels\nand lesions", "2. Follow-up, aligned:\ndetected lesions",
              f"3. Cut into regions\n({G}\u00d7{G} grid on the baseline)", "4. Label each region\n(shown on the follow-up)"]
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 4.7))
    for k, (ax, img) in enumerate(zip(axes, [base, follow, base, follow])):
        ax.imshow(img)
        crop(ax, rows, cols, img.shape)
        ax.set_title(titles[k], fontsize=13, color=INK)
    draw_grid(axes[2], rows, cols, cells, labels=False, line="#5f6a76")
    draw_grid(axes[3], rows, cols, cells, labels=True, line="#5f6a76", ink=INK, halo="white")
    n_valid, n_bad = int(cells.valid.sum()), int((cells.valid & (cells.z == 1)).sum())
    axes[2].set_xlabel(f"{n_valid} regions with enough usable retina", fontsize=10.5, color=MUTED)
    axes[3].set_xlabel(f"1 (orange) = worsened: {n_bad} regions\n0 = not worsened", fontsize=10.5, color=MUTED)
    handles = [Rectangle((0, 0), 1, 1, color=c) for c, _ in LESION_COLOUR.values()] + [Rectangle((0, 0), 1, 1, color="#b9bdc4")]
    fig.legend(handles, [n for _, n in LESION_COLOUR.values()] + ["vessel"], loc="lower left", bbox_to_anchor=(0.005, 0.045),
               ncol=5, frameon=False, fontsize=10, handlelength=1.0, columnspacing=1.4)
    fig.text(0.008, 0.012, "One training eye, drawn from the segmentation masks (lesions thickened so they can be seen). "
             "Source images: usama10/retinal-dr-longitudinal (CC BY-NC 4.0).", fontsize=9.5, color=MUTED)
    fig.tight_layout(rect=(0, 0.10, 1, 0.985), w_pad=0.6)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)
    print("wrote", path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--key")
    ap.add_argument("--candidates", help="folder for a contact sheet of candidate eyes")
    ap.add_argument("--masks", action="store_true", help="draw from the segmentation masks only (no photograph)")
    args = ap.parse_args()
    cfg, root = load_protocol(), data_root()
    pairs = pd.read_csv(root / "processed" / "pairs_final.csv", dtype={"key": str})
    lab = pd.read_parquet(root / "processed" / f"labelled_g{G}.parquet")
    lab = lab[lab.split == "train"]                       # training eyes only
    pairs = pairs[pairs.split == "train"].set_index("key")
    if args.candidates:
        per = lab[lab.valid].groupby("key").agg(n=("z", "size"), bad=("z", "sum"), prog=("progressed", "first"))
        per = per.join(pairs[["median_reproj_error", "common_area", "ncc_final"]])
        pick = per[(per.bad.between(3, 7)) & (per.n >= 26) & (per.median_reproj_error < 2.0) & (per.common_area > 0.95)]
        pick = pick.sort_values("ncc_final", ascending=False).head(8)
        print(pick)
        for key in pick.index:
            figure(root, cfg, pairs.loc[key], lab[lab.key == key], Path(args.candidates) / f"cand_{key}.png")
        return
    if args.masks:
        figure_masks(root, cfg, pairs.loc[args.key], lab[lab.key == args.key], OUT / "pipeline_example_masks.png")
    else:
        figure(root, cfg, pairs.loc[args.key], lab[lab.key == args.key], OUT / "pipeline_example.png")


if __name__ == "__main__":
    main()
