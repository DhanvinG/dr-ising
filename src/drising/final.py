"""Shared pieces of the frozen final analysis (scripts 14, 15 and 16).

Design frozen on 2026-12-16 (DEVIATIONS.md, entries 12 to 15):

  independent   J = 0, L2 strength chosen on validation Brier (protocol grid)
  spatial       J held at the value of J_GRID with the lowest validation Brier,
                other coefficients refitted by pseudolikelihood at the same L2
  xgboost       same features and patient weights, settings chosen on validation Brier

Read-outs
  most probable map   spatial: exact minimum-energy map; independent and
                      xgboost: probability above 0.5 (the same thing for J = 0)
  tuned threshold     probability above t, with t chosen per model on the
                      validation eyes for mean patient-level Dice (secondary)
"""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pandas as pd
from scipy.special import expit

from . import PROJECT_ROOT, data_root, load_protocol
from .features import FeatureSpec, add_neighbour_means, transform
from .ising import gibbs_marginals, grid_graph
from .metrics import brier, dice
from .solvers import exact

J_GRID = [0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
THRESHOLDS = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5]
MODELS = ["independent", "spatial", "xgboost"]
FROZEN = PROJECT_ROOT / "results" / "frozen_design.json"
XGB_DIR = PROJECT_ROOT / "results" / "frozen_models"


def load_grid(g: int, splits: list[str]):
    """Regional table for one grid restricted to `splits`, and one record per eye.

    Rows of other splits are dropped before anything is computed from them.
    """
    cfg = load_protocol()
    wn = cfg["grid"]["neighbour_weights"]
    df = pd.read_parquet(data_root() / "processed" / f"labelled_g{g}.parquet")
    df = add_neighbour_means(df, wn["orthogonal"], wn["diagonal"])      # within-eye baseline features only
    df = df[df["split"].isin(splits)].reset_index(drop=True)
    df["nsum"] = 0.0
    eyes = []
    for key, b in df.groupby("key", sort=False):
        v = b["valid"].to_numpy()
        idx = b.index[v].to_numpy()
        graph = grid_graph(v.reshape(g, g), wn["orthogonal"], wn["diagonal"])
        df.loc[idx, "nsum"] = graph.neighbour_sum(df.loc[idx, "z"].to_numpy().astype(float))
        eyes.append({"key": key, "pid": int(b["patient_num"].iloc[0]), "split": b["split"].iloc[0], "idx": idx, "graph": graph})
    return df, eyes


def spec_to_dict(spec: FeatureSpec) -> dict:
    return {"names": list(spec.names), "impute": spec.impute, "mean": spec.mean, "std": spec.std}


def spec_from_dict(d: dict) -> FeatureSpec:
    return FeatureSpec(names=d["names"], impute=d["impute"], mean=d["mean"], std=d["std"])


def predict_eye(df, eye, spec, beta_ind, beta_sp, J, xgb_model, seed: int, gibbs: dict) -> dict:
    """Probabilities and most probable maps of the three models for one eye."""
    from .baselines import predict_xgb

    phi = transform(df.loc[eye["idx"]], spec)
    z = df.loc[eye["idx"], "z"].to_numpy().astype(np.int8)
    h_ind, h_sp = phi @ beta_ind, phi @ beta_sp
    p_sp = gibbs_marginals(h_sp, J, eye["graph"], gibbs["chains"], gibbs["burn_in_sweeps"], gibbs["retained_total"], seed=seed)
    p_x = predict_xgb(xgb_model, phi)
    return {"key": eye["key"], "pid": eye["pid"], "z": z, "h_sp": h_sp,
            "p": {"independent": expit(h_ind), "spatial": p_sp, "xgboost": p_x},
            "map": {"independent": (h_ind > 0).astype(np.int8),
                    "spatial": exact.solve_exact(h_sp, J, eye["graph"])[0].astype(np.int8),
                    "xgboost": (p_x > 0.5).astype(np.int8)}}


def patient_mean(values, pids) -> pd.Series:
    return pd.Series(np.asarray(values, dtype=float)).groupby(np.asarray(pids)).mean()


def tune_threshold(preds: list[dict], model: str) -> float:
    """Threshold with the highest mean patient-level Dice; ties go to the higher threshold (fewer positives)."""
    pids = [p["pid"] for p in preds]
    score = {t: patient_mean([dice((p["p"][model] > t).astype(np.int8), p["z"]) for p in preds], pids).mean() for t in THRESHOLDS}
    best = max(score.values())
    return max(t for t, s in score.items() if s >= best - 1e-12)


def eye_table(preds: list[dict], base_rate: float, thresholds: dict) -> pd.DataFrame:
    rows = []
    for p in preds:
        z = p["z"]
        r = {"key": p["key"], "pid": p["pid"], "n": len(z), "obs_any": float(z.any()), "obs_share": float(z.mean()),
             "brier_ref": brier(np.full(len(z), base_rate), z), "dice_empty": dice(np.zeros_like(z), z)}
        for m in MODELS:
            zt = (p["p"][m] > thresholds[m]).astype(np.int8)
            r.update({f"brier_{m}": brier(p["p"][m], z), f"dice_{m}": dice(p["map"][m], z), f"dice_thr_{m}": dice(zt, z),
                      f"map_empty_{m}": float(p["map"][m].sum() == 0), f"thr_empty_{m}": float(zt.sum() == 0),
                      f"expected_{m}": float(p["p"][m].sum()), f"mean_p_{m}": float(p["p"][m].mean())})
        rows.append(r)
    return pd.DataFrame(rows)


def file_hash(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_frozen() -> dict:
    """The frozen design, refused if the file no longer matches the hash recorded beside it."""
    recorded = (FROZEN.with_suffix(".sha256")).read_text(encoding="utf-8").split()[0]
    if file_hash(FROZEN) != recorded:
        raise RuntimeError("results/frozen_design.json does not match its recorded hash: the design was changed after the freeze")
    return json.loads(FROZEN.read_text(encoding="utf-8"))
