import cv2
import numpy as np
import pandas as pd

from drising import load_protocol
from drising.agents import LESIONS, PairMasks
from drising.cohort import stratified_patient_split
from drising.features import add_neighbour_means, fit_features, patient_weights, transform
from drising.labels import apply_label_rule, fit_label_rule
from drising.registration import register_pair, rescale_affine


def synthetic_fundus(seed=0, size=(684, 1024)):
    """A disc-shaped textured 'retina' with dark curvy 'vessels' so SIFT has something to match."""
    rng = np.random.default_rng(seed)
    h, w = size
    img = np.zeros((h, w, 3), np.uint8)
    yy, xx = np.mgrid[:h, :w]
    disc = (xx - w / 2) ** 2 + (yy - h / 2) ** 2 < (0.47 * h) ** 2
    tex = cv2.GaussianBlur(rng.normal(120, 40, (h, w)).astype(np.float32), (0, 0), 3)
    base = np.clip(tex, 30, 220).astype(np.uint8)
    for _ in range(25):
        pts = np.cumsum(rng.normal(0, 25, (12, 2)), axis=0) + rng.uniform([100, 100], [w - 100, h - 100])
        cv2.polylines(base, [pts.astype(np.int32)], False, int(rng.integers(20, 60)), int(rng.integers(2, 5)))
    for c, gain in enumerate((0.3, 1.0, 0.8)):
        img[:, :, c] = np.where(disc, np.clip(base * gain, 0, 255), 0)
    return img


def test_registration_recovers_a_known_affine():
    cfg = load_protocol()["registration"]
    base = synthetic_fundus(1)
    ang, s, tx, ty = np.deg2rad(4.0), 1.05, 12.0, -7.0
    A_true = np.array([[s * np.cos(ang), -s * np.sin(ang), tx], [s * np.sin(ang), s * np.cos(ang), ty]])
    # follow-up = baseline moved by the inverse, so that follow -> base is A_true
    follow = cv2.warpAffine(base, cv2.invertAffineTransform(A_true), (base.shape[1], base.shape[0]))
    r = register_pair(base, follow, cfg)
    assert r.ok and r.n_inliers >= cfg["qc"]["min_inliers"]
    A = np.array(r.affine_ref)
    corners = np.array([[200, 150, 1], [800, 150, 1], [500, 550, 1]], float)
    assert np.max(np.abs(corners @ A.T - corners @ A_true.T)) < 1.5  # within 1.5 px everywhere
    assert abs(r.scale - s) < 0.01 and abs(r.rotation_deg - 4.0) < 0.3
    assert r.median_reproj_error < 2.0


def test_registration_rejects_unrelated_images():
    cfg = load_protocol()["registration"]
    r = register_pair(synthetic_fundus(2), synthetic_fundus(3), cfg)
    assert (not r.ok) or r.n_inliers < cfg["qc"]["min_inliers"]


def test_rescale_affine_round_trip():
    A = np.array([[1.02, -0.03, 5.0], [0.03, 1.02, -4.0]])
    s_f, s_b = 1024 / 3472, 1024 / 2992
    A_full = rescale_affine(A, s_f, s_b)
    p_full = np.array([1500.0, 900.0, 1.0])  # a follow-up pixel at full resolution
    via_ref = (A @ np.array([p_full[0] * s_f, p_full[1] * s_f, 1.0])) / s_b
    assert np.allclose(A_full @ p_full, via_ref)


def make_pair_masks():
    h = w = 240
    fov = np.zeros((h, w), np.uint8)
    cv2.circle(fov, (120, 120), 118, 1, -1)
    z = lambda: np.zeros((h, w), np.uint8)  # noqa: E731
    lb = {k: z() for k in LESIONS}
    lf = {k: z() for k in LESIONS}
    lb["HEM"][100:110, 100:110] = 1          # 100 px at baseline, cell (row 3, col 3) of an 8x8 grid
    lf["HEM"][100:120, 100:120] = 1          # grows to 400 px
    lb["MA"][30:33, 120:123] = 1             # two separate microaneurysms -> count 2
    lb["MA"][40:43, 130:133] = 1
    vessel = z()
    vessel[:, 118:122] = 1
    return PairMasks(fov, fov, vessel, lb, lf), fov


def test_agent_table_measures_area_fractions():
    pm, fov = make_pair_masks()
    t = pm.grid_table(8).set_index(["row", "col"])
    assert len(t) == 64
    cell = t.loc[(3, 3)]
    area = 30 * 30  # bbox 4..237 -> ~29-30 px cells; check against the exact cell size instead
    r0, r1, c0, c1 = pm.bbox
    rows = np.round(np.linspace(r0, r1, 9)).astype(int)
    cols = np.round(np.linspace(c0, c1, 9)).astype(int)
    area = (rows[4] - rows[3]) * (cols[4] - cols[3])
    inside = lambda m: m[rows[3]:rows[4], cols[3]:cols[4]].sum()  # noqa: E731
    hb, hf = np.zeros_like(fov), np.zeros_like(fov)
    hb[100:110, 100:110] = 1
    hf[100:120, 100:120] = 1
    assert np.isclose(cell["HEM_base"], inside(hb) / area)
    assert np.isclose(cell["d_HEM"], (inside(hf) - inside(hb)) / area)
    assert t["MA_count"].sum() == 2
    assert not t.loc[(0, 0), "valid"]          # corner of the bounding box is outside the disc
    assert t.loc[(3, 3), "valid"]
    assert t.loc[(3, 3), "V"] > 0 and t.loc[(3, 0), "V"] == 0


def toy_agents(n_eyes=40, g=6, seed=0):
    rng = np.random.default_rng(seed)
    frames = []
    for e in range(n_eyes):
        rr, cc = np.meshgrid(np.arange(g), np.arange(g), indexing="ij")
        d = pd.DataFrame({"key": f"{e:05d}_0", "patient_num": e // 2, "grid": g, "row": rr.ravel(), "col": cc.ravel()})
        d["valid"] = True
        d["split"] = "train" if e < 30 else "val"
        d["stable"] = e % 3 != 0
        for k in LESIONS:
            d[f"{k}_base"] = rng.uniform(0, 0.02, g * g)
            noise = rng.normal(0, 0.002, g * g)
            d[f"d_{k}"] = noise + (0.0 if d["stable"].iloc[0] else rng.uniform(0, 0.02, g * g))
        d["V"], d["MA_count"] = rng.uniform(0.05, 0.2, g * g), rng.integers(0, 3, g * g)
        d["pos_x"], d["pos_y"] = (d["col"] + 0.5) / g * 2 - 1, (d["row"] + 0.5) / g * 2 - 1
        d["pos_r"] = np.hypot(d["pos_x"], d["pos_y"])
        d["age"], d["hba1c"], d["fasting_glucose"] = 60 + e % 7, (np.nan if e % 5 == 0 else 7.0 + e % 3), 6.0
        d["grade_worse_base"], d["is_male"], d["hypertension"] = 1 + e % 3, e % 2, (np.nan if e % 4 == 0 else 1)
        frames.append(d)
    return pd.concat(frames, ignore_index=True)


def test_label_rule_uses_only_stable_training_regions():
    a = toy_agents()
    rule = fit_label_rule(a, grid=6)
    ref = a[(a.split == "train") & a.stable]
    assert rule.n_reference_regions == len(ref)
    lab = apply_label_rule(a, rule)
    ref_rate = lab.loc[ref.index, "z"].mean()
    assert abs(ref_rate - 0.05) < 0.01                     # 95th percentile -> 5% of reference regions
    assert lab.loc[~a.stable, "z"].mean() > 3 * ref_rate   # unstable eyes are labelled worsened far more often
    # changing validation rows must not change the rule
    b = a.copy()
    b.loc[b.split == "val", [f"d_{k}" for k in LESIONS]] += 1.0
    assert fit_label_rule(b, grid=6).tau == rule.tau


def test_features_are_fitted_on_training_rows_only():
    a = add_neighbour_means(toy_agents())
    tr = a[a.split == "train"]
    spec = fit_features(tr)
    X = transform(a, spec)
    assert X.shape == (len(a), len(spec.names)) and np.isfinite(X).all()
    assert np.allclose(X[:, 0], 1.0)
    Xtr = transform(tr, spec)
    k = spec.names.index("V")
    assert abs(Xtr[:, k].mean()) < 1e-9 and abs(Xtr[:, k].std() - 1) < 1e-9
    assert X[:, spec.names.index("missing_hba1c")].sum() > 0
    w = patient_weights(a)
    per_patient = pd.Series(w).groupby(a["patient_num"].to_numpy()).sum()
    assert np.allclose(per_patient, 1.0)                    # every patient has equal total weight


def test_neighbour_mean_of_a_constant_field_is_that_constant():
    a = toy_agents(n_eyes=2)
    a["V"] = 0.1
    out = add_neighbour_means(a)
    assert np.allclose(out["nb_V"], 0.1)


def test_split_keeps_patients_whole_and_stratified():
    pts = pd.DataFrame({"patient_num": np.arange(500), "progressed": np.arange(500) % 5 == 0})
    s = stratified_patient_split(pts, {"train": 0.8, "val": 0.1, "test": 0.1}, seed=1)
    assert s.index.is_unique and len(s) == 500
    pts["split"] = pts.patient_num.map(s)
    frac = pts.groupby("split").progressed.mean()
    assert np.allclose(frac, 0.2, atol=0.01)
    assert pts.split.value_counts().to_dict() == {"train": 400, "val": 50, "test": 50}
    # the assignment must not depend on the order of the input rows
    s2 = stratified_patient_split(pts.sample(frac=1, random_state=3), {"train": 0.8, "val": 0.1, "test": 0.1}, seed=1)
    assert s2.sort_index().equals(s.sort_index())
