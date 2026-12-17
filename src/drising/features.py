"""Baseline-only feature vector phi_i for each regional agent.

phi_i = [1, own regional features, neighbour means of the same, position,
         patient covariates, missingness indicators]

Imputation values and standardisation come from TRAINING rows only and are
stored in the returned FeatureSpec so validation and test rows are transformed
identically. Nothing here reads a follow-up measurement.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REGIONAL = ["V", "MA_base", "HEM_base", "EX_base", "CWS_base", "MA_count"]
POSITION = ["pos_x", "pos_y", "pos_r"]
CONTINUOUS = ["age", "hba1c", "fasting_glucose", "grade_worse_base"]
BINARY = ["is_male", "hypertension"]


def add_neighbour_means(agents: pd.DataFrame, w_orth: float = 1.0, w_diag: float = 2 ** -0.5) -> pd.DataFrame:
    """Weighted mean of each regional feature over a cell's valid 8-neighbours (one grid, many eyes)."""
    df = agents.copy()
    g = int(df["grid"].iloc[0])
    n_eyes = df["key"].nunique()
    df = df.sort_values(["key", "row", "col"]).reset_index(drop=True)
    assert len(df) == n_eyes * g * g, "agent table must hold every cell of every eye"
    valid = df["valid"].to_numpy().reshape(n_eyes, g, g).astype(float)
    shifts = [(0, 1, w_orth), (0, -1, w_orth), (1, 0, w_orth), (-1, 0, w_orth),
              (1, 1, w_diag), (1, -1, w_diag), (-1, 1, w_diag), (-1, -1, w_diag)]

    def shifted(a, dr, dc):
        out = np.zeros_like(a)
        src = a[:, max(0, -dr): g - max(0, dr), max(0, -dc): g - max(0, dc)]
        out[:, max(0, dr): g - max(0, -dr), max(0, dc): g - max(0, -dc)] = src
        return out

    wsum = sum(w * shifted(valid, dr, dc) for dr, dc, w in shifts)
    for col in REGIONAL:
        x = df[col].to_numpy().reshape(n_eyes, g, g) * valid
        num = sum(w * shifted(x, dr, dc) for dr, dc, w in shifts)
        df[f"nb_{col}"] = (num / np.maximum(wsum, 1e-12)).ravel()
    return df


@dataclass
class FeatureSpec:
    names: list = field(default_factory=list)
    impute: dict = field(default_factory=dict)   # column -> fill value (training median / mode)
    mean: dict = field(default_factory=dict)
    std: dict = field(default_factory=dict)


def _raw_frame(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    for c in REGIONAL:
        # area fractions and counts are zero-heavy and right-skewed: square root before scaling
        out[c] = np.sqrt(df[c].to_numpy())
        out[f"nb_{c}"] = np.sqrt(df[f"nb_{c}"].to_numpy())
    for c in POSITION + CONTINUOUS + BINARY:
        out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy()
    return out


def fit_features(train: pd.DataFrame) -> FeatureSpec:
    raw = _raw_frame(train)
    spec = FeatureSpec()
    for c in raw.columns:
        col = raw[c]
        if c in BINARY:
            spec.impute[c] = float(col.mode(dropna=True).iloc[0]) if col.notna().any() else 0.0
        else:
            spec.impute[c] = float(col.median()) if col.notna().any() else 0.0
        filled = col.fillna(spec.impute[c])
        spec.mean[c] = float(filled.mean())
        spec.std[c] = float(filled.std(ddof=0)) or 1.0
    spec.names = ["const"] + list(raw.columns) + [f"missing_{c}" for c in CONTINUOUS + BINARY]
    return spec


def transform(df: pd.DataFrame, spec: FeatureSpec) -> np.ndarray:
    raw = _raw_frame(df)
    cols = [np.ones(len(raw))]
    for c in raw.columns:
        cols.append(((raw[c].fillna(spec.impute[c]) - spec.mean[c]) / spec.std[c]).to_numpy())
    for c in CONTINUOUS + BINARY:
        cols.append(raw[c].isna().to_numpy().astype(float))
    return np.column_stack(cols)


def patient_weights(df: pd.DataFrame) -> np.ndarray:
    """Each patient gets equal total weight, split over their eyes, then over each eye's regions."""
    n_eyes = df.groupby("patient_num")["key"].transform("nunique")
    n_cells = df.groupby("key")["key"].transform("size")
    return (1.0 / (n_eyes * n_cells)).to_numpy()
