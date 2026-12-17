"""Freeze the final design from TRAINING and VALIDATION data. The test set is not read.

For every grid size:
  independent  L2 strength with the lowest validation Brier (protocol grid)
  spatial      coupling J held at each value of J_GRID, other coefficients refitted
               at the independent model's L2; the J with the lowest validation Brier
  xgboost      settings with the lowest validation Brier
  thresholds   per model, for the secondary read-out, tuned on validation eyes

Everything the test stage needs is written to results/frozen_design.json with a
hash beside it; scripts/15_final_test.py refuses to run if the file was changed.
"""
import json
import sys
from datetime import datetime

import numpy as np

from drising import load_protocol
from drising import final as F
from drising.baselines import PARAM_GRID, fit_xgb, predict_xgb
from drising.features import fit_features, patient_weights, transform
from drising.ising import fit_pseudolikelihood, gibbs_marginals
from drising.metrics import brier
from scipy.special import expit

PRIMARY_GRID = 6       # protocol rule (validation Brier, one-standard-error, prefer coarser): results/model_selection.md


def val_brier(per_eye, pids):
    pm = F.patient_mean(per_eye, pids)
    return float(pm.mean()), float(pm.std(ddof=1) / np.sqrt(len(pm)))


def main():
    cfg = load_protocol()
    gb = cfg["model"]["gibbs"]
    out = {"frozen_at": datetime.now().isoformat(timespec="seconds"), "primary_grid": PRIMARY_GRID, "label_rule": "protocol",
           "J_grid": F.J_GRID, "thresholds_grid": F.THRESHOLDS, "gibbs": gb, "grids": {}}
    F.XGB_DIR.mkdir(parents=True, exist_ok=True)
    for g in cfg["grid"]["candidates"]:
        df, eyes = F.load_grid(g, ["train", "val"])
        assert set(df["split"]) == {"train", "val"}
        tr = df[(df["split"] == "train") & df["valid"]]
        spec = fit_features(tr)
        phi, z, ns, w = transform(tr, spec), tr["z"].to_numpy(), tr["nsum"].to_numpy(), patient_weights(tr)
        base = float(np.sum(w * z) / np.sum(w))
        val = [e for e in eyes if e["split"] == "val"]
        pids = [e["pid"] for e in val]
        phi_val = [transform(df.loc[e["idx"]], spec) for e in val]
        z_val = [df.loc[e["idx"], "z"].to_numpy() for e in val]

        ind = {}
        for l2 in cfg["model"]["l2_grid"]:
            fit = fit_pseudolikelihood(phi, z, ns, w, l2, fit_J=False)
            ind[l2] = (fit.beta, val_brier([brier(expit(p @ fit.beta), zz) for p, zz in zip(phi_val, z_val)], pids))
        l2 = min(ind, key=lambda k: ind[k][1][0])
        beta_ind, (b_ind, se_ind) = ind[l2]

        sp = {}
        for J in F.J_GRID:
            fit = fit_pseudolikelihood(phi, z, ns, w, l2, J_fixed=J)
            scores = [brier(gibbs_marginals(p @ fit.beta, J, e["graph"], gb["chains"], gb["burn_in_sweeps"], gb["retained_total"], seed=k), zz)
                      for k, (e, p, zz) in enumerate(zip(val, phi_val, z_val))]
            sp[J] = (fit.beta, val_brier(scores, pids))
        J = min(sp, key=lambda k: sp[k][1][0])
        beta_sp, (b_sp, se_sp) = sp[J]

        xg = {}
        for i, params in enumerate(PARAM_GRID):
            m = fit_xgb(phi, z, w, params)
            xg[i] = (m, val_brier([brier(predict_xgb(m, p), zz) for p, zz in zip(phi_val, z_val)], pids))
        ix = min(xg, key=lambda k: xg[k][1][0])
        model, (b_x, se_x) = xg[ix]
        model.save_model(F.XGB_DIR / f"xgb_g{g}.json")

        preds = [F.predict_eye(df, e, spec, beta_ind, beta_sp, J, model, seed=k, gibbs=gb) for k, e in enumerate(val)]
        thr = {m: F.tune_threshold(preds, m) for m in F.MODELS}
        out["grids"][str(g)] = {
            "spec": F.spec_to_dict(spec), "train_prevalence": base, "l2": l2, "beta_independent": beta_ind.tolist(),
            "J": J, "beta_spatial": beta_sp.tolist(), "xgb_params": PARAM_GRID[ix], "xgb_file": f"xgb_g{g}.json",
            "xgb_hash": F.file_hash(F.XGB_DIR / f"xgb_g{g}.json"), "thresholds": thr,
            "validation": {"n_patients": len(set(pids)), "n_eyes": len(val),
                           "brier_independent": b_ind, "se_independent": se_ind, "brier_spatial": b_sp, "se_spatial": se_sp,
                           "brier_xgboost": b_x, "se_xgboost": se_x,
                           "brier_spatial_by_J": {f"{k:g}": v[1][0] for k, v in sp.items()}}}
        print(f"grid {g:>2}: L2 {l2:g}  J {J:g}  val Brier independent {b_ind:.5f}  spatial {b_sp:.5f}  xgboost {b_x:.5f}  "
              f"thresholds {thr}  xgb {PARAM_GRID[ix]}", flush=True)

    F.FROZEN.write_text(json.dumps(out, indent=1), encoding="utf-8")
    F.FROZEN.with_suffix(".sha256").write_text(F.file_hash(F.FROZEN) + "  frozen_design.json\n", encoding="utf-8")
    print("frozen:", F.FROZEN.name, F.file_hash(F.FROZEN)[:16])


if __name__ == "__main__":
    if F.FROZEN.exists() and "--refreeze" not in sys.argv:
        sys.exit("results/frozen_design.json already exists; the design is frozen")
    main()
