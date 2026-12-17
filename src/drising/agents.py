"""Regional agents: lay a g x g grid over the baseline retinal field and measure each cell.

All masks are in the BASELINE image frame (follow-up masks already warped).
Area fractions are taken over the common usable field inside each cell, so a
cell that is half outside the field is not diluted.
"""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd

LESIONS = ("MA", "HEM", "EX", "CWS")


def _integral(mask: np.ndarray) -> np.ndarray:
    return cv2.integral((mask > 0).astype(np.uint8), sdepth=cv2.CV_64F)


def _block_sums(ii: np.ndarray, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Sum of a mask in every grid cell from its integral image."""
    r0, r1 = rows[:-1, None], rows[1:, None]
    c0, c1 = cols[None, :-1], cols[None, 1:]
    return ii[r1, c1] - ii[r0, c1] - ii[r1, c0] + ii[r0, c0]


def field_bbox(fov_base: np.ndarray) -> tuple[int, int, int, int]:
    """Bounding box (r0, r1, c0, c1) of the baseline usable field; the grid is laid over it."""
    rr = np.flatnonzero(fov_base.any(axis=1))
    cc = np.flatnonzero(fov_base.any(axis=0))
    return int(rr[0]), int(rr[-1]) + 1, int(cc[0]), int(cc[-1]) + 1


class PairMasks:
    """Integral images of one registered pair, reusable across every grid size."""

    def __init__(self, fov_base, fov_common, vessel_base, lesions_base: dict, lesions_follow: dict):
        self.bbox = field_bbox(fov_base)
        common = fov_common > 0
        self.ii_common = _integral(common)
        self.ii_vessel = _integral((vessel_base > 0) & common)
        self.ii_base = {k: _integral((lesions_base[k] > 0) & common) for k in LESIONS}
        self.ii_follow = {k: _integral((lesions_follow[k] > 0) & common) for k in LESIONS}
        # microaneurysm count: one point per connected component, at its centroid
        n, _, _, cent = cv2.connectedComponentsWithStats(((lesions_base["MA"] > 0) & common).astype(np.uint8), 8)
        pts = np.zeros(common.shape, np.uint8)
        if n > 1:
            c = np.round(cent[1:]).astype(int)
            pts[np.clip(c[:, 1], 0, pts.shape[0] - 1), np.clip(c[:, 0], 0, pts.shape[1] - 1)] = 1
        self.ii_ma_count = _integral(pts)

    def grid_table(self, g: int, min_valid_fraction: float = 0.5) -> pd.DataFrame:
        r0, r1, c0, c1 = self.bbox
        rows = np.round(np.linspace(r0, r1, g + 1)).astype(int)
        cols = np.round(np.linspace(c0, c1, g + 1)).astype(int)
        cell_area = np.diff(rows)[:, None] * np.diff(cols)[None, :]
        common = _block_sums(self.ii_common, rows, cols)
        denom = np.maximum(common, 1.0)
        rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
        out = {
            "grid": g,
            "row": rr.ravel(),
            "col": cc.ravel(),
            "valid_fraction": (common / cell_area).ravel(),
            "V": (_block_sums(self.ii_vessel, rows, cols) / denom).ravel(),
            "MA_count": _block_sums(self.ii_ma_count, rows, cols).ravel(),
        }
        for k in LESIONS:
            b = _block_sums(self.ii_base[k], rows, cols) / denom
            f = _block_sums(self.ii_follow[k], rows, cols) / denom
            out[f"{k}_base"], out[f"{k}_follow"], out[f"d_{k}"] = b.ravel(), f.ravel(), (f - b).ravel()
        df = pd.DataFrame(out)
        df["valid"] = df["valid_fraction"] >= min_valid_fraction
        # normalised position of the cell centre in the field's bounding box, in [-1, 1]
        df["pos_x"] = (df["col"] + 0.5) / g * 2 - 1
        df["pos_y"] = (df["row"] + 0.5) / g * 2 - 1
        df["pos_r"] = np.hypot(df["pos_x"], df["pos_y"])
        return df
