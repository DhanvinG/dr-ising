"""Segment vessels and lesions for every image in a QC-passing pair (GPU).

Usage:  python scripts/05_segment.py [--limit N] [--overlays K] [--device cuda] [--shard i/n]

Writes one packed mask PNG per image under <data>/interim/masks/ (resumable) and,
for the first K images, a colour overlay under <data>/interim/qc_seg/ for visual QC.
"""
import argparse
import time

import cv2
import numpy as np
import pandas as pd

from drising import data_root, load_protocol
from drising.registration import read_bgr, resize_to_width
from drising.segmentation import segment_image, unpack, write_mask

CFG = load_protocol()
ROOT = data_root()
COLOURS = {"CWS": (63, 166, 236), "EX": (142, 241, 140), "HEM": (240, 152, 68), "MA": (255, 0, 255)}  # BGR


def mask_name(rel_path: str) -> str:
    return rel_path.replace("/", "__").replace(" ", "_").rsplit(".", 1)[0] + ".png"


def overlay(img_bgr, packed, out_path):
    small = resize_to_width(img_bgr, packed.shape[1])
    m = unpack(packed)
    vis = small.copy()
    vis[m["vessel"] > 0] = (0.5 * vis[m["vessel"] > 0] + 0.5 * np.array([255, 255, 255])).astype(np.uint8)
    for k, col in COLOURS.items():
        big = cv2.dilate(m[k], np.ones((3, 3), np.uint8))  # thicken so tiny lesions are visible
        vis[big > 0] = col
    panel = np.hstack([small, vis])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 88])[1].tofile(str(out_path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--overlays", type=int, default=0)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--shard", default="0/1", help="i/n: do every n-th image starting at i (run n copies side by side)")
    a = ap.parse_args()

    reg = pd.read_csv(ROOT / "interim" / "registration.csv", dtype={"key": str})
    reg = reg[reg.pass_qc.fillna(False).astype(bool)]
    images = pd.unique(pd.concat([reg.baseline_path, reg.followup_path]))
    out_dir = ROOT / "interim" / "masks"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [p for p in images if not (out_dir / mask_name(p)).exists()]
    i, n = (int(x) for x in a.shard.split("/"))
    todo = todo[i::n]
    if a.limit:
        todo = todo[: a.limit]
    print(f"{len(images) - len(todo)} masks exist, {len(todo)} to do", flush=True)
    width = int(CFG["segmentation"]["mask_width"])
    t0 = time.perf_counter()
    for k, rel in enumerate(todo, 1):
        img = read_bgr(ROOT / "raw" / rel)
        packed = segment_image(img, width, device=a.device)
        write_mask(out_dir / mask_name(rel), packed)
        if k <= a.overlays:
            overlay(img, packed, ROOT / "interim" / "qc_seg" / mask_name(rel).replace(".png", ".jpg"))
        if k % 50 == 0 or k == len(todo):
            el = time.perf_counter() - t0
            print(f"  {k}/{len(todo)}  {el / k:.2f} s/image  eta {el / k * (len(todo) - k) / 60:.1f} min", flush=True)
    print("SEGMENTATION DONE")


if __name__ == "__main__":
    main()
