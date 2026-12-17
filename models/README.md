# Fitted models

The weights of all 21 tested models: three kinds at each of seven grid sizes (6, 8, 10, 12, 16, 20, 24).
They were fixed before the test set was read; this folder is a tidy copy made by `scripts/19_export_models.py`
from `results/frozen_design.json` and `results/frozen_models/`.

| File | Model |
|---|---|
| `ising_g{G}.json` | the independent Ising model (J = 0) and the spatial Ising model (J = 0.1): one coefficient per feature, plus the feature scaling |
| `xgb_g{G}.json` | the XGBoost model, in XGBoost's own JSON format (`xgboost.Booster().load_model(...)`) |
| `index.json` | one line per model |

The Ising models are small: 28 coefficients each (27 features and a constant). For a region with scaled features `x`, the field is
`h = beta · x`. The independent model predicts `p = 1 / (1 + exp(-h))`. The spatial model has the energy
`E(z) = -sum_i h_i z_i - J sum_(i<j) w_ij z_i z_j` over the eight neighbours of each region (weight 1 for side
neighbours, 1/sqrt(2) for diagonal ones); its probabilities come from Gibbs sampling and its most probable map from
an exact minimum cut. `drising.final.predict_eye` does all of this.

Features are scaled as in `drising.features.transform`: area fractions and counts are square-rooted, missing values
are filled with `feature_scaling.impute`, then `(value - mean) / std`.

These models are derived from a CC BY-NC 4.0 dataset and are for non-commercial research only. They are not a
clinical tool.
