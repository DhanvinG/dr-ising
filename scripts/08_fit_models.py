"""Fit the spatial (J learned) and independent (J = 0) models on every grid and
choose regularisation and grid on the VALIDATION set. The test set is not read.

For each grid and each L2 strength:
  * features: baseline-only, imputation and scaling from training rows
  * fit: regularised maximum pseudolikelihood, each patient equal total weight
  * validation probabilities: spatial model from Gibbs sampling (4 chains,
    1,000 burn-in sweeps, 10,000 retained), independent model in closed form
  * Brier score averaged within eye, then within patient, then across patients

Grid choice: lowest validation Brier of the spatial model, then the one-standard-
error rule in favour of the coarser grid. Brier skill (relative to predicting
the training prevalence everywhere) is reported because raw Brier is not
comparable across grids with different prevalence.

Writes results/model_selection.md, results/model_selection.csv, results/model_fits.json
"""
import json
import sys

import numpy as np
import pandas as pd
from scipy.special import expit

from drising import PROJECT_ROOT, data_root, load_protocol
from drising.features import add_neighbour_means, fit_features, patient_weights, transform
from drising.ising import fit_pseudolikelihood, gibbs_marginals, grid_graph
from drising.metrics import brier, dice
from drising.solvers import exact


def eye_blocks(df, g, cfg):
    """Yield (key, patient, valid-row index array, graph) for each eye; df sorted by key,row,col."""
    wo, wd = cfg["grid"]["neighbour_weights"]["orthogonal"], cfg["grid"]["neighbour_weights"]["diagonal"]
    for key, block in df.groupby("key", sort=False):
        valid = block["valid"].to_numpy().reshape(g, g)
        yield key, int(block["patient_num"].iloc[0]), block.index[block["valid"].to_numpy()], grid_graph(valid, wo, wd)


def patient_mean_se(per_eye: pd.DataFrame, col: str):
    per_patient = per_eye.groupby("patient_num")[col].mean()
    return float(per_patient.mean()), float(per_patient.std(ddof=1) / np.sqrt(len(per_patient)))


def main():
    cfg = load_protocol()
    root = data_root()
    gb = cfg["model"]["gibbs"]
    rows, fits = [], {}
    for g in cfg["grid"]["candidates"]:
        df = pd.read_parquet(root / "processed" / f"labelled_g{g}.parquet")
        df = add_neighbour_means(df, cfg["grid"]["neighbour_weights"]["orthogonal"], cfg["grid"]["neighbour_weights"]["diagonal"])
        df = df[df["split"].isin(["train", "val"])].reset_index(drop=True)      # test rows dropped here
        df["nsum"] = 0.0
        graphs = {}
        for key, pid, idx, graph in eye_blocks(df, g, cfg):
            df.loc[idx, "nsum"] = graph.neighbour_sum(df.loc[idx, "z"].to_numpy().astype(float))
            graphs[key] = (pid, idx, graph)
        tr = df[(df["split"] == "train") & df["valid"]]
        spec = fit_features(tr)
        phi_tr, z_tr, n_tr, w_tr = transform(tr, spec), tr["z"].to_numpy(), tr["nsum"].to_numpy(), patient_weights(tr)
        base_rate = float(np.sum(w_tr * z_tr) / np.sum(w_tr))
        val_keys = [k for k in graphs if df.loc[graphs[k][1][0], "split"] == "val"]
        phi_val = {k: transform(df.loc[graphs[k][1]], spec) for k in val_keys}
        for l2 in cfg["model"]["l2_grid"]:
            for model, fit_J in (("spatial", True), ("independent", False)):
                fit = fit_pseudolikelihood(phi_tr, z_tr, n_tr, w_tr, l2, fit_J=fit_J)
                per_eye = []
                for s, k in enumerate(val_keys):
                    pid, idx, graph = graphs[k]
                    h = phi_val[k] @ fit.beta
                    z = df.loc[idx, "z"].to_numpy()
                    if fit_J:
                        p = gibbs_marginals(h, fit.J, graph, gb["chains"], gb["burn_in_sweeps"], gb["retained_total"], seed=s)
                    else:
                        p = expit(h)
                    # most probable map: exact minimum-energy configuration (spatial) or p > 0.5 (independent)
                    if fit_J and (fit.J >= 0 or graph.n <= 22):
                        z_map = exact.solve_exact(h, fit.J, graph)[0]
                    elif fit_J:
                        z_map = (p > 0.5).astype(np.int8)
                    else:
                        z_map = (h > 0).astype(np.int8)
                    per_eye.append({"patient_num": pid, "brier": brier(p, z), "brier_ref": brier(np.full(len(z), base_rate), z),
                                    "mean_p": float(p.mean()), "mean_z": float(z.mean()),
                                    "dice_map": dice(z_map, z), "dice_empty": dice(np.zeros_like(z), z),
                                    "map_empty": float(z_map.sum() == 0), "obs_empty": float(z.sum() == 0)})
                pe = pd.DataFrame(per_eye)
                b, se = patient_mean_se(pe, "brier")
                bref, _ = patient_mean_se(pe, "brier_ref")
                rows.append({"grid": g, "model": model, "l2": l2, "J": fit.J, "converged": fit.converged,
                             "val_brier": b, "val_brier_se": se, "val_brier_ref": bref, "val_skill": 1 - b / bref if bref > 0 else 0.0,
                             "val_mean_p": float(pe.mean_p.mean()), "val_mean_z": float(pe.mean_z.mean()),
                             "val_dice_map": patient_mean_se(pe, "dice_map")[0], "val_dice_empty_map": patient_mean_se(pe, "dice_empty")[0],
                             "val_map_empty_share": float(pe.map_empty.mean()), "val_obs_empty_share": float(pe.obs_empty.mean()),
                             "train_prevalence": base_rate, "n_val_eyes": len(pe), "n_val_patients": pe.patient_num.nunique(),
                             "n_train_cells": len(tr)})
                fits[f"g{g}_{model}_l2{l2}"] = {"beta": dict(zip(spec.names, fit.beta.tolist())), "J": fit.J}
                print(f"grid {g:>2} {model:<11} l2={l2:<7g} J={fit.J:+.3f}  val Brier {b:.5f} ± {se:.5f}  skill {rows[-1]['val_skill']:+.4f}", flush=True)

    res = pd.DataFrame(rows)
    res.to_csv(PROJECT_ROOT / "results" / "model_selection.csv", index=False)
    (PROJECT_ROOT / "results" / "model_fits.json").write_text(json.dumps(fits, indent=1), encoding="utf-8")

    best = res.loc[res.groupby(["grid", "model"])["val_brier"].idxmin()]
    sp = best[best.model == "spatial"].sort_values("grid").reset_index(drop=True)
    ind = best[best.model == "independent"].set_index("grid")
    top = sp.loc[sp.val_brier.idxmin()]
    within = sp[sp.val_brier <= top.val_brier + top.val_brier_se]
    chosen = int(within.grid.min())
    by_skill = int(sp.loc[sp.val_skill.idxmax(), "grid"])

    L = ["# Model selection (validation set only)\n",
         "Generated by `scripts/08_fit_models.py`. Best L2 strength per grid and model, chosen on validation Brier.\n",
         "| Grid | Train prevalence | Spatial: L2 | J | Brier ± SE | Skill | Independent: L2 | Brier ± SE | Skill | Spatial − independent Brier |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for r in sp.itertuples():
        i = ind.loc[r.grid]
        L.append(f"| {r.grid}×{r.grid} | {100 * r.train_prevalence:.2f}% | {r.l2:g} | {r.J:+.3f} | {r.val_brier:.5f} ± {r.val_brier_se:.5f} | {r.val_skill:+.4f} | "
                 f"{i.l2:g} | {i.val_brier:.5f} ± {i.val_brier_se:.5f} | {i.val_skill:+.4f} | {r.val_brier - i.val_brier:+.5f} |")
    L += ["",
          f"- Lowest validation Brier (spatial model): **{int(top.grid)}×{int(top.grid)}**.",
          f"- One-standard-error rule, preferring the coarser grid: **{chosen}×{chosen}**.",
          f"- Highest Brier skill: {by_skill}×{by_skill} (reported for interpretation; raw Brier falls automatically as cells get rarer).",
          f"- Validation set: {int(sp.n_val_patients.iloc[0])} patients, {int(sp.n_val_eyes.iloc[0])} eyes.",
          ""]
    L += ["## Most-probable-map check (validation)\n",
          "Dice of the single most probable map against the observed map. *Empty map* is the score of predicting no worsening anywhere: under the protocol's convention an eye with no observed worsening scores 1 for an empty prediction.\n",
          "| Grid | Observed maps that are empty | Dice: always-empty map | Spatial: Dice | Spatial: predicted maps that are empty | Independent: Dice | Independent: predicted maps that are empty |",
          "|---|---|---|---|---|---|---|"]
    for r in sp.itertuples():
        i = ind.loc[r.grid]
        L.append(f"| {r.grid}×{r.grid} | {100 * r.val_obs_empty_share:.0f}% | {r.val_dice_empty_map:.3f} | {r.val_dice_map:.3f} | {100 * r.val_map_empty_share:.0f}% | {i.val_dice_map:.3f} | {100 * i.val_map_empty_share:.0f}% |")
    L.append("")
    if (sp.J < 0).any():
        L.append("**Warning:** a negative coupling J was fitted on at least one grid; the exact min-cut reference needs J ≥ 0.\n")
    (PROJECT_ROOT / "results" / "model_selection.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    sys.stdout.reconfigure(encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
