"""Pair and register follow-up images to baseline images, patient by patient.

Why this re-pairs instead of trusting the manifest: a trial on 2026-12-14 found
manifest pairs that are different eyes (optic disc on opposite sides). So for
each patient every baseline image is matched against every follow-up image, the
one-to-one assignment with the most RANSAC inliers is kept, and only then is the
ECC refinement run. A pair of different eyes cannot be registered, so it fails
QC instead of entering the cohort.

Usage:  python scripts/03_register.py [--limit N] [--panels K] [--workers W]

Writes <data>/interim/registration.csv (one row per baseline image, resumable by
patient) and QC panels under <data>/interim/qc_reg/. Registration never looks at
grades, labels or the split.
"""
import argparse
import json
import re
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from drising import data_root, load_protocol
from drising.registration import passes_qc, prepare, read_bgr, register_prepared, warp_to_base

cv2.setNumThreads(1)  # module level so spawned workers inherit it: one core per worker
CFG = load_protocol()
REG = CFG["registration"]
ROOT = data_root()
BASE_DIR = "baseline fundus images"
FOLLOW_DIR = "2 year follow-up fundus images"
IMG_EXT = {".jpg", ".jpeg", ".png"}


def index_images() -> dict:
    """patient number -> {'base': [relative paths], 'follow': [relative paths]} (sorted)."""
    idx: dict[int, dict] = {}
    for folder in sorted((ROOT / "raw" / BASE_DIR).iterdir()):
        if folder.is_dir() and folder.name.isdigit():
            files = sorted(
                p.name for p in folder.iterdir() if p.suffix.lower() in IMG_EXT and not p.name.startswith(".")
            )  # skip macOS "._*" resource-fork files shipped in the dataset
            idx.setdefault(int(folder.name), {"base": [], "follow": []})["base"] = [
                f"{BASE_DIR}/{folder.name}/{f}" for f in files
            ]
    for p in sorted((ROOT / "raw" / FOLLOW_DIR).iterdir()):
        m = re.match(r"^(\d+)_", p.name)
        if m and p.suffix.lower() in IMG_EXT and not p.name.startswith("."):
            idx.setdefault(int(m.group(1)), {"base": [], "follow": []})["follow"].append(f"{FOLLOW_DIR}/{p.name}")
    return idx


def qc_panel(pb, pf, affine_ref, out_path: Path) -> None:
    gf = warp_to_base(pf.gray, np.array(affine_ref), pb.shape)
    tile = 64
    yy, xx = np.indices(pb.gray.shape)
    checker = np.where(((yy // tile) + (xx // tile)) % 2 == 0, pb.gray, gf)
    overlay = np.dstack([gf, pb.gray, gf])  # magenta/green: misalignment shows as coloured fringes
    panel = np.hstack([cv2.cvtColor(checker, cv2.COLOR_GRAY2BGR), overlay])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode(".jpg", panel, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tofile(str(out_path))


def work(job):
    pid, base_files, follow_files, manifest_pairs, want_panel = job
    rows = []
    try:
        prep, size = {}, {}
        for f in base_files + follow_files:
            img = read_bgr(ROOT / "raw" / f)
            size[f] = (img.shape[1], img.shape[0])
            prep[f] = prepare(img, REG)
        nb, nf = len(base_files), len(follow_files)
        inl = np.zeros((nb, nf))
        for i, b in enumerate(base_files):
            for j, f in enumerate(follow_files):
                r = register_prepared(prep[b], prep[f], REG, ecc=False)
                inl[i, j] = r.n_inliers if r.ok else 0
        chosen = {}
        if nb and nf:
            ri, ci = linear_sum_assignment(-inl)
            chosen = {int(i): int(j) for i, j in zip(ri, ci)}
        for i, b in enumerate(base_files):
            row = {
                "key": f"{pid:05d}_{i}", "patient_num": pid, "baseline_path": b,
                "n_base_images": nb, "n_follow_images": nf, "inlier_matrix": json.dumps(inl.astype(int).tolist()),
                "base_w": size[b][0], "base_h": size[b][1],
            }
            if i not in chosen:
                row.update(ok=False, fail_reason="no follow-up image left to pair", pass_qc=False, pass_qc_strict=False)
                rows.append(row)
                continue
            f = follow_files[chosen[i]]
            r = register_prepared(prep[b], prep[f], REG, ecc=True)
            d = r.to_dict()
            d["affine_ref"] = json.dumps(d["affine_ref"]) if d["affine_ref"] is not None else ""
            row.update(d)
            row.update(
                followup_path=f, follow_w=size[f][0], follow_h=size[f][1],
                in_manifest=(b, f) in manifest_pairs,
                pass_qc=passes_qc(r, REG["qc"]), pass_qc_strict=passes_qc(r, REG["qc"], strict=True),
            )
            if want_panel and r.ok:
                qc_panel(prep[b], prep[f], r.affine_ref, ROOT / "interim" / "qc_reg" / f"{row['key']}.jpg")
            rows.append(row)
    except Exception as e:  # a failed patient is a recorded exclusion, not a crash
        rows.append({"key": f"{pid:05d}_x", "patient_num": pid, "ok": False,
                     "fail_reason": f"error: {type(e).__name__}: {e}", "pass_qc": False, "pass_qc_strict": False})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="number of patients")
    ap.add_argument("--panels", type=int, default=0, help="QC panels for this many patients (-1 = all)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()

    man = pd.read_csv(ROOT / "raw" / CFG["dataset"]["manifest"], dtype={"key": str, "patient_id": str})
    man_pairs = {}
    for r in man.itertuples():
        man_pairs.setdefault(int(r.patient_id), set()).add((r.baseline_path, r.followup_path))

    idx = index_images()
    out_csv = ROOT / "interim" / "registration.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    done = pd.read_csv(out_csv, dtype={"key": str}) if out_csv.exists() else pd.DataFrame(columns=["key", "patient_num"])
    todo = [p for p in sorted(idx) if p not in set(done.patient_num.astype(int)) and idx[p]["base"]]
    if a.limit:
        todo = todo[: a.limit]
    jobs = [
        (p, idx[p]["base"], idx[p]["follow"], man_pairs.get(p, set()), a.panels < 0 or k < a.panels)
        for k, p in enumerate(todo)
    ]
    print(f"{done.patient_num.nunique()} patients done, {len(jobs)} to do", flush=True)
    rows = []
    with Pool(a.workers) as pool:
        for k, part in enumerate(pool.imap_unordered(work, jobs), 1):
            rows.extend(part)
            if k % 40 == 0 or k == len(jobs):
                pd.concat([done, pd.DataFrame(rows)], ignore_index=True).to_csv(out_csv, index=False)
                print(f"  {k}/{len(jobs)} patients", flush=True)
    allr = pd.concat([done, pd.DataFrame(rows)], ignore_index=True)
    allr.to_csv(out_csv, index=False)
    print(
        f"baseline images {len(allr)}; registered {int(allr.ok.astype(bool).sum())}; "
        f"pass QC {int(allr.pass_qc.astype(bool).sum())}; strict {int(allr.pass_qc_strict.astype(bool).sum())}"
    )


if __name__ == "__main__":
    cv2.setNumThreads(1)
    main()
