"""Per-eye evaluation metrics (proposal section 4)."""
from __future__ import annotations

import numpy as np


def dice(pred: np.ndarray, obs: np.ndarray) -> float:
    """Spatial Dice. Both maps empty -> 1; exactly one empty -> 0."""
    pred = np.asarray(pred).astype(bool)
    obs = np.asarray(obs).astype(bool)
    a, b = pred.sum(), obs.sum()
    if a == 0 and b == 0:
        return 1.0
    return float(2.0 * np.logical_and(pred, obs).sum() / (a + b))


def hamming(pred: np.ndarray, obs: np.ndarray) -> float:
    """Normalised Hamming error: fraction of valid regions predicted wrongly."""
    return float(np.mean(np.asarray(pred).astype(bool) != np.asarray(obs).astype(bool)))


def burden_error(pred: np.ndarray, obs: np.ndarray) -> float:
    """Absolute error in the fraction of worsening regions."""
    return float(abs(np.mean(np.asarray(pred, dtype=float)) - np.mean(np.asarray(obs, dtype=float))))


def brier(prob: np.ndarray, obs: np.ndarray) -> float:
    return float(np.mean((np.asarray(prob, dtype=float) - np.asarray(obs, dtype=float)) ** 2))


def brier_skill(prob: np.ndarray, obs: np.ndarray, base_rate: float) -> float:
    """1 - Brier / Brier(always predict base_rate). Comparable across grids."""
    ref = brier(np.full(len(obs), base_rate), obs)
    return float(1.0 - brier(prob, obs) / ref) if ref > 0 else 0.0
