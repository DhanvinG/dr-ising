"""Build the regional agent tables: one parquet per grid size.

For every retained pair: warp the follow-up masks into the baseline frame with
the registration transform, lay each candidate grid over the baseline field and
measure every cell at both visits.

Writes <data>/processed/agents_g{G}.parquet  (all cells of all eyes, valid or not).
No label is created here; see 07_labels.py.
"""
import importlib.util
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from drising import data_root, load_protocol
from drising.agents import LESIONS, PairMasks
from drising.registration import rescale_affine
from drising.segmentation import read_mask, unpack

_spec = importlib.util.spec_from_file_location("seg05", Path(__file__).with_name("05_segment.py"))
_seg05 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_seg05)
mask_name = _seg05.mask_name


def main():
    cfg = load_protocol()
    root = data_root()
    pairs = pd.read_csv(root / "processed" / "pairs_final.csv", dtype={"key": str})
    ref_w, mask_w = cfg["registration"]["reference_width"], cfg["segmentation"]["mask_width"]
    grids = cfg["grid"]["candidates"]
    tables = {g: [] for g in grids}
    missing = 0
    for k, r in enumerate(pairs.itertuples(), 1):
        pb = root / "interim" / "masks" / mask_name(r.baseline_path)
        pf = root / "interim" / "masks" / mask_name(r.followup_path)
        if not (pb.exists() and pf.exists()):
            missing += 1
            continue
        mb, mf = read_mask(pb), read_mask(pf)
        # both masks are at mask_width, so the same factor converts either to the reference scale
        A = rescale_affine(np.array(json.loads(r.affine_ref)), ref_w / mask_w, ref_w / mask_w)
        mf_w = cv2.warpAffine(mf, A, (mb.shape[1], mb.shape[0]), flags=cv2.INTER_NEAREST, borderValue=0)
        ub, uf = unpack(mb), unpack(mf_w)
        pm = PairMasks(
            ub["fov"], ub["fov"] & uf["fov"], ub["vessel"],
            {x: ub[x] for x in LESIONS}, {x: uf[x] for x in LESIONS},
        )
        for g in grids:
            t = pm.grid_table(g, cfg["grid"]["min_valid_fraction"])
            t.insert(0, "key", r.key)
            t.insert(1, "patient_num", r.patient_num)
            tables[g].append(t)
        if k % 100 == 0:
            print(f"  {k}/{len(pairs)}", flush=True)
    for g in grids:
        df = pd.concat(tables[g], ignore_index=True)
        df.to_parquet(root / "processed" / f"agents_g{g}.parquet", index=False)
        print(f"grid {g:>2}: {df.key.nunique()} eyes, {len(df)} cells, {int(df.valid.sum())} valid")
    if missing:
        print(f"WARNING: {missing} pairs skipped because a mask is missing")


if __name__ == "__main__":
    main()
