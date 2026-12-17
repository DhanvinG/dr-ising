"""Worsening labels (proposal Eq. 3):  s_i = sum_k max(0, d_ik / sigma_k),  z_i = [s_i > tau].

sigma_k and tau come ONLY from valid regions of clinically stable TRAINING eyes.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

from .agents import LESIONS


@dataclass
class LabelRule:
    grid: int
    sigma: dict  # lesion class -> SD of the change in stable training eyes
    tau: float
    tau_percentile: float
    n_reference_regions: int

    def to_dict(self) -> dict:
        return asdict(self)


def worsening_score(df: pd.DataFrame, sigma: dict) -> np.ndarray:
    s = np.zeros(len(df))
    for k in LESIONS:
        s += np.maximum(0.0, df[f"d_{k}"].to_numpy() / sigma[k])
    return s


def fit_label_rule(
    agents: pd.DataFrame, grid: int, tau_percentile: float = 95.0, sigma_floor: float = 1e-6
) -> LabelRule:
    """`agents` must already be restricted to one grid. Uses rows with split == 'train' & stable & valid."""
    ref = agents[(agents["split"] == "train") & agents["stable"].astype(bool) & agents["valid"]]
    if len(ref) == 0:
        raise ValueError("no stable training regions to derive the label rule from")
    sigma = {k: max(float(ref[f"d_{k}"].std(ddof=1)), sigma_floor) for k in LESIONS}
    tau = float(np.percentile(worsening_score(ref, sigma), tau_percentile))
    return LabelRule(grid=grid, sigma=sigma, tau=tau, tau_percentile=tau_percentile, n_reference_regions=len(ref))


def apply_label_rule(agents: pd.DataFrame, rule: LabelRule) -> pd.DataFrame:
    out = agents.copy()
    out["s"] = worsening_score(out, rule.sigma)
    out["z"] = (out["s"] > rule.tau).astype(np.int8)
    return out
