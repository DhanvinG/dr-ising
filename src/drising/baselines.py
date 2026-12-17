"""Non-agent baseline: gradient-boosted trees on the same baseline-only features.

It sees exactly the feature matrix the Ising models see (including the
neighbour means of baseline features) and the same per-patient weights, but has
no coupling between the outcomes of neighbouring regions.
"""
from __future__ import annotations

import numpy as np
import xgboost as xgb

PARAM_GRID = [
    {"max_depth": d, "learning_rate": lr, "min_child_weight": mcw}
    for d in (2, 3, 4) for lr in (0.03, 0.1) for mcw in (1.0, 10.0)
]


def fit_xgb(phi_train, z_train, w_train, params: dict, n_estimators: int = 300, seed: int = 0) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=n_estimators, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
        objective="binary:logistic", tree_method="hist", n_jobs=8, random_state=seed, **params,
    )
    w = np.asarray(w_train, dtype=float)
    model.fit(phi_train[:, 1:], z_train, sample_weight=w / w.mean())      # column 0 is the constant
    return model


def predict_xgb(model, phi) -> np.ndarray:
    return model.predict_proba(phi[:, 1:])[:, 1]
