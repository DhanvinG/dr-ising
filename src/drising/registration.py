"""Follow-up -> baseline registration: CLAHE green channel, SIFT, RANSAC affine, ECC refinement.

All matching happens at a fixed reference width (1024 px by default) so the
quality-control numbers mean the same thing for every pair. The returned
affine maps follow-up pixels to baseline pixels at that reference scale;
`rescale_affine` converts it to any other pair of image scales.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass
class RegResult:
    ok: bool                      # a transform was estimated at all
    affine_ref: list | None       # 2x3, follow-up(ref) -> baseline(ref)
    n_keypoints_base: int = 0
    n_keypoints_follow: int = 0
    n_matches: int = 0
    n_inliers: int = 0
    inlier_ratio: float = 0.0
    median_reproj_error: float = float("nan")   # px at reference width, over RANSAC inliers, final transform
    p90_reproj_error: float = float("nan")
    ncc_sift: float = float("nan")              # masked correlation of the two images after SIFT+RANSAC
    ncc_final: float = float("nan")             # ... after ECC (if accepted)
    ecc_used: bool = False
    common_area: float = 0.0                    # common field / smaller usable field
    scale: float = float("nan")                 # sqrt(|det A|)
    rotation_deg: float = float("nan")
    fail_reason: str = ""

    def to_dict(self) -> dict:
        return asdict(self)


def read_bgr(path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)  # handles non-ASCII / spaced Windows paths
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cannot decode image: {path}")
    return img


def resize_to_width(img: np.ndarray, width: int, interp=cv2.INTER_AREA) -> np.ndarray:
    h, w = img.shape[:2]
    if w == width:
        return img
    return cv2.resize(img, (width, int(round(h * width / w))), interpolation=interp)


def fov_mask(img_bgr: np.ndarray, erode_frac: float = 0.01) -> np.ndarray:
    """Usable retinal field: bright region of the photograph, largest component, slightly eroded."""
    lum = img_bgr.max(axis=2)
    lum = cv2.GaussianBlur(lum, (0, 0), 2)
    thr = max(10.0, 0.08 * float(np.percentile(lum, 99)))
    m = (lum > thr).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
    if n <= 1:
        return np.zeros(m.shape, np.uint8)
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == keep).astype(np.uint8)
    # fill holes (dark lesions / vessels touching the threshold)
    ff = m.copy()
    pad = cv2.copyMakeBorder(ff, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    cv2.floodFill(pad, None, (0, 0), 2)
    m = (pad[1:-1, 1:-1] != 2).astype(np.uint8)
    k = max(3, int(round(erode_frac * m.shape[1])) | 1)
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    return m


def clahe_green(img_bgr: np.ndarray, clip_limit: float = 2.0, tile_grid: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile_grid, tile_grid))
    return clahe.apply(img_bgr[:, :, 1])


def _masked_ncc(a: np.ndarray, b: np.ndarray, m: np.ndarray) -> float:
    sel = m > 0
    if sel.sum() < 100:
        return float("nan")
    x = a[sel].astype(np.float64)
    y = b[sel].astype(np.float64)
    x -= x.mean()
    y -= y.mean()
    den = np.sqrt((x * x).sum() * (y * y).sum())
    return float((x * y).sum() / den) if den > 0 else float("nan")


def rescale_affine(affine_ref: np.ndarray, s_follow: float, s_base: float) -> np.ndarray:
    """Convert follow(ref)->base(ref) into follow(other)->base(other).

    s_follow, s_base: reference_width / other_width for each image
    (i.e. the factor that maps the other scale to the reference scale).
    """
    a = np.asarray(affine_ref, dtype=np.float64).copy()
    a[:, :2] *= s_follow / s_base
    a[:, 2] /= s_base
    return a


def warp_to_base(img: np.ndarray, affine: np.ndarray, base_shape, nearest: bool = False) -> np.ndarray:
    h, w = base_shape[:2]
    flag = cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR
    return cv2.warpAffine(img, np.asarray(affine, dtype=np.float64), (w, h), flags=flag, borderValue=0)


@dataclass
class Prepared:
    """One image, resized to the reference width, with its SIFT features."""

    gray: np.ndarray
    mask: np.ndarray
    xy: np.ndarray        # (n, 2) keypoint coordinates
    desc: np.ndarray | None
    shape: tuple


def prepare(img_bgr: np.ndarray, cfg: dict) -> Prepared:
    img = resize_to_width(img_bgr, int(cfg["reference_width"]))
    mask = fov_mask(img)
    gray = clahe_green(img, cfg["clahe"]["clip_limit"], cfg["clahe"]["tile_grid"])
    kp, desc = cv2.SIFT_create(nfeatures=5000, contrastThreshold=0.02).detectAndCompute(gray, mask)
    xy = np.float32([k.pt for k in kp]).reshape(-1, 2)
    return Prepared(gray, mask, xy, desc, img.shape)


def _plausible(A: np.ndarray, qc: dict) -> bool:
    """Same-eye fundus pairs differ by a modest zoom and a small rotation, never a reflection."""
    det = float(np.linalg.det(A[:, :2]))
    if det <= 0:
        return False
    scale = np.sqrt(det)
    rot = abs(np.degrees(np.arctan2(A[1, 0], A[0, 0])))
    lo, hi = qc["scale_range"]
    return lo <= scale <= hi and rot <= qc["max_rotation_deg"]


def register_prepared(pb: Prepared, pf: Prepared, cfg: dict, ecc: bool = True) -> RegResult:
    """Estimate the follow-up -> baseline affine at the reference width."""
    qc = cfg["qc"]
    res = RegResult(ok=False, affine_ref=None, n_keypoints_base=len(pb.xy), n_keypoints_follow=len(pf.xy))
    if pb.desc is None or pf.desc is None or len(pb.xy) < 8 or len(pf.xy) < 8:
        res.fail_reason = "too few keypoints"
        return res

    knn = cv2.BFMatcher(cv2.NORM_L2).knnMatch(pf.desc, pb.desc, k=2)
    good = [p[0] for p in knn if len(p) == 2 and p[0].distance < cfg["sift_ratio"] * p[1].distance]
    res.n_matches = len(good)
    if len(good) < 6:
        res.fail_reason = "too few matches"
        return res
    src = pf.xy[[m.queryIdx for m in good]]
    dst = pb.xy[[m.trainIdx for m in good]]
    A, inl = cv2.estimateAffine2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=float(cfg["ransac_reproj_threshold"]),
        maxIters=5000, confidence=0.999,
    )
    if A is None or inl is None or int(inl.sum()) < 6:
        res.fail_reason = "RANSAC failed"
        return res
    inl = inl.ravel().astype(bool)
    res.n_inliers = int(inl.sum())
    res.inlier_ratio = float(inl.mean())
    if not _plausible(A, qc):
        res.fail_reason = "implausible transform"
        return res

    def reproj(aff):
        return np.linalg.norm(src[inl] @ aff[:, :2].T + aff[:, 2] - dst[inl], axis=1)

    def common(aff):
        return pb.mask & warp_to_base(pf.mask, aff, pb.shape, nearest=True)

    ncc_sift = _masked_ncc(pb.gray, warp_to_base(pf.gray, A, pb.shape), common(A))
    A_final, ecc_used, ncc_final = A, False, ncc_sift
    if ecc:
        # ECC refinement. OpenCV's warp maps template (baseline) -> input (follow-up): the inverse of A.
        try:
            W = cv2.invertAffineTransform(A).astype(np.float32)
            crit = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, int(cfg["ecc"]["iterations"]), float(cfg["ecc"]["eps"]))
            # inputMask marks valid pixels of the *input* image (the follow-up)
            _, W = cv2.findTransformECC(pb.gray, pf.gray, W, cv2.MOTION_AFFINE, crit, pf.mask, 5)
            A_ecc = cv2.invertAffineTransform(W).astype(np.float64)
            ncc_ecc = _masked_ncc(pb.gray, warp_to_base(pf.gray, A_ecc, pb.shape), common(A_ecc))
            # accept only a genuine refinement: better correlation, still plausible, and the
            # independent SIFT landmarks must not move by more than a pixel
            if (
                np.isfinite(ncc_ecc) and ncc_ecc >= ncc_sift and _plausible(A_ecc, qc)
                and np.median(reproj(A_ecc)) <= np.median(reproj(A)) + 1.0
            ):
                A_final, ecc_used, ncc_final = A_ecc, True, ncc_ecc
        except cv2.error:
            pass

    err = reproj(A_final)
    det = float(np.linalg.det(A_final[:, :2]))
    smaller = min(float(pb.mask.sum()), float(pf.mask.sum()) * abs(det))
    res.ok = True
    res.affine_ref = A_final.tolist()
    res.median_reproj_error = float(np.median(err))
    res.p90_reproj_error = float(np.percentile(err, 90))
    res.ncc_sift, res.ncc_final, res.ecc_used = float(ncc_sift), float(ncc_final), ecc_used
    res.common_area = float(common(A_final).sum() / smaller) if smaller > 0 else 0.0
    res.scale = float(np.sqrt(abs(det)))
    res.rotation_deg = float(np.degrees(np.arctan2(A_final[1, 0], A_final[0, 0])))
    return res


def register_pair(base_bgr: np.ndarray, follow_bgr: np.ndarray, cfg: dict, ecc: bool = True) -> RegResult:
    return register_prepared(prepare(base_bgr, cfg), prepare(follow_bgr, cfg), cfg, ecc=ecc)


def passes_qc(r: RegResult, qc: dict, strict: bool = False) -> bool:
    if not r.ok:
        return False
    limit = qc["strict_max_median_reproj_error"] if strict else qc["max_median_reproj_error"]
    return (
        r.common_area >= qc["min_common_area"]
        and r.median_reproj_error < limit
        and r.n_inliers >= qc["min_inliers"]
    )
