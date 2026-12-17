"""Patient-level paired statistics (proposal sections 4-5)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def patient_level(df: pd.DataFrame, value: str, patient: str = "patient_id") -> pd.Series:
    """Average eye-level values within patient (one number per patient)."""
    return df.groupby(patient)[value].mean()


def paired_summary(per_patient_diff: np.ndarray, n_boot: int = 10000, seed: int = 0) -> dict:
    """Mean and median paired difference, patient-level bootstrap 95% CI, Wilcoxon signed-rank."""
    d = np.asarray(per_patient_diff, dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boot = d[idx].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    if np.allclose(d, 0):
        stat, p = np.nan, 1.0  # all differences zero: the test is undefined, no evidence of a difference
    else:
        stat, p = wilcoxon(d, alternative="two-sided", zero_method="wilcox")
    return {
        "n_patients": int(len(d)),
        "mean_diff": float(d.mean()),
        "median_diff": float(np.median(d)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "wilcoxon_stat": float(stat),
        "wilcoxon_p": float(p),
        "n_nonzero": int(np.sum(d != 0)),
    }
