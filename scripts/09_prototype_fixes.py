"""PROTOTYPE, exploratory: candidate fixes for the problems in results/FINDINGS.md.

Uses training and validation rows only; test rows are dropped on load. Nothing here
changes configs/protocol.yaml. Every number is a validation number and several
choices below were made while looking at validation data, so treat the output as
guidance for a design decision, not as a result.

  A. Label thresholds: protocol tau versus thresholds taken from non-zero scores.
  B. Model: coupling J held at a grid of values (beta refitted each time), the
     proposal's free-J fit, and the centred autologistic form.
  C. Read-out: lowest-energy map after adding a constant c to every field
     (c tuned on training eyes for Dice); J = 0 gets the same rule.
  D. Endpoints: Dice on all eyes, Dice on eyes with observed worsening,
     eye-level "any worsening" AUC.

Writes results/prototype_fixes.md and results/prototype_fixes.json
"""
import json
import sys

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.optimize import minimize
from scipy.special import expit
from sklearn.metrics import roc_auc_score

from drising import PROJECT_ROOT, data_root, load_protocol
from drising.features import add_neighbour_means, fit_features, patient_weights, transform
from drising.ising import fit_pseudolikelihood, gibbs_marginals, grid_graph
from drising.metrics import brier, dice
from drising.solvers import exact
from drising.stats import paired_summary

CFG, ROOT = load_protocol(), data_root()
L2 = 0.01
J_GRID = [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0]
SHIFTS = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0]
RUNS = [(6, "protocol"), (8, "protocol"), (12, "protocol"), (16, "protocol"), (8, "nz50"), (12, "nz50")]
OUT, STORE = [], {}


def add(x=""):
    OUT.append(x)
    print(x, flush=True)


def load_grid(g):
    wn = CFG["grid"]["neighbour_weights"]
    df = pd.read_parquet(ROOT / "processed" / f"labelled_g{g}.parquet")
    df = add_neighbour_means(df, wn["orthogonal"], wn["diagonal"])
    df = df[df.split.isin(["train", "val"])].reset_index(drop=True)          # test rows dropped here
    df["stable"], df["progressed"] = df["stable"].astype(bool), df["progressed"].astype(bool)
    eyes = []
    for key, b in df.groupby("key", sort=False):
        v = b["valid"].to_numpy()
        eyes.append({"key": key, "pid": int(b.patient_num.iloc[0]), "split": b.split.iloc[0], "idx": b.index[v].to_numpy(),
                     "graph": grid_graph(v.reshape(g, g), wn["orthogonal"], wn["diagonal"])})
    return df, eyes


def thresholds(df):
    ref = df[(df.split == "train") & df.stable & df.valid]
    nz = ref.s[ref.s > 0]
    return {"protocol": float(np.percentile(ref.s, CFG["labels"]["tau_percentile"])),
            "nz50": float(np.percentile(nz, 50)), "nz75": float(np.percentile(nz, 75))}


def set_label(df, eyes, tau):
    z = (df["s"].to_numpy() > tau).astype(float)
    ns = np.zeros(len(df))
    for e in eyes:
        ns[e["idx"]] = e["graph"].neighbour_sum(z[e["idx"]])
    df["zz"], df["nsum"] = z, ns


def train_adjacency(eyes):
    blocks = []
    for e in eyes:
        if e["split"] == "train":
            g = e["graph"]
            blocks.append(sp.coo_matrix((np.r_[g.w, g.w], (np.r_[g.ei, g.ej], np.r_[g.ej, g.ei])), shape=(g.n, g.n)))
    return sp.block_diag(blocks, format="csr")


def fit_centred(phi, z, nsum, wgt, W, l2, beta0):
    """Centred autologistic model: P(z_i = 1 | rest) = sigmoid(h_i + J * sum_j w_ij (z_j - mu_j)), mu_j = sigmoid(h_j)."""
    wgt = wgt / wgt.sum()
    d = phi.shape[1]
    pen = (phi.std(axis=0) > 0).astype(float)

    def fun(theta):
        beta, J = theta[:d], theta[d]
        lin = phi @ beta
        mu = expit(lin)
        c = W @ mu
        eta = lin + J * (nsum - c)
        loss = np.sum(wgt * (np.logaddexp(0, eta) - z * eta)) + 0.5 * l2 * np.sum(pen * beta * beta)
        r = wgt * (expit(eta) - z)
        gb = phi.T @ r - J * (phi.T @ (mu * (1 - mu) * (W @ r))) + l2 * pen * beta
        return loss, np.concatenate([gb, [r @ (nsum - c)]])

    res = minimize(fun, np.concatenate([beta0, [0.0]]), jac=True, method="L-BFGS-B", options={"maxiter": 3000})
    return res.x[:d], float(res.x[d])


def field(e, phi_eye, beta, J, centred):
    h = phi_eye[e["key"]] @ beta
    return h - J * e["graph"].neighbour_sum(expit(h)) if centred else h


def evaluate(df, eyes, phi_eye, beta, J, base_rate, centred=False):
    rows = []
    for k, e in enumerate([e for e in eyes if e["split"] == "val"]):
        h = field(e, phi_eye, beta, J, centred)
        z = df["zz"].to_numpy()[e["idx"]]
        p = expit(h) if J == 0 else gibbs_marginals(h, J, e["graph"], 4, 1000, 10000, seed=k)
        rows.append({"pid": e["pid"], "brier": brier(p, z), "ref": brier(np.full(len(z), base_rate), z),
                     "mean_p": p.mean(), "mean_z": z.mean(), "any": float(z.any()), "expected": p.sum()})
    r = pd.DataFrame(rows)
    pp = r.groupby("pid")[["brier", "ref"]].mean()
    return {"brier": float(pp.brier.mean()), "se": float(pp.brier.std(ddof=1) / np.sqrt(len(pp))),
            "skill": float(1 - pp.brier.mean() / pp.ref.mean()), "mean_p": float(r.mean_p.mean()), "mean_z": float(r.mean_z.mean()),
            "auc_any": float(roc_auc_score(r["any"], r.expected)) if r["any"].nunique() == 2 else float("nan")}


def best_map(h, J, graph):
    return exact.solve_exact(h, J, graph)[0] if J > 0 else (h > 0).astype(np.int8)


def decode(df, eyes, phi_eye, beta, J, centred, tune_keys):
    """Tune the constant c on training eyes for Dice, then score validation eyes."""
    zcol = df["zz"].to_numpy()
    tune = [e for e in eyes if e["key"] in tune_keys]
    score = {}
    for c in SHIFTS:
        r = pd.DataFrame([{"pid": e["pid"], "d": dice(best_map(field(e, phi_eye, beta, J, centred) + c, J, e["graph"]), zcol[e["idx"]])} for e in tune])
        score[c] = r.groupby("pid").d.mean().mean()
    c_star = max(score, key=score.get)
    rows = []
    for e in eyes:
        if e["split"] != "val":
            continue
        z = zcol[e["idx"]]
        zm = best_map(field(e, phi_eye, beta, J, centred) + c_star, J, e["graph"])
        rows.append({"pid": e["pid"], "dice": dice(zm, z), "obs_nonempty": bool(z.any()), "pred_empty": float(zm.sum() == 0),
                     "pred_burden": float(zm.mean()), "obs_burden": float(z.mean())})
    r = pd.DataFrame(rows)
    ne = r[r.obs_nonempty]
    return {"c": c_star, "train_dice": float(score[c_star]), "train_dice_c0": float(score[0.0]),
            "dice_all": float(r.groupby("pid").dice.mean().mean()), "dice_nonempty": float(ne.groupby("pid").dice.mean().mean()),
            "pred_empty": float(r.pred_empty.mean()), "pred_burden": float(r.pred_burden.mean()), "obs_burden": float(r.obs_burden.mean()),
            "per_patient": r.groupby("pid").dice.mean()}


def label_section(grids):
    add("## A. Label thresholds\n")
    add("*protocol*: 95th percentile of the score in stable training regions (0 on most grids). *nz50 / nz75*: median / upper quartile of the **non-zero** scores in stable training regions, so the smallest half / three quarters of measured increases no longer count.\n")
    add("| Grid | Rule | τ | Worsened cells: stable | Worsened cells: progressed | Ratio | Eyes with no worsened cell | Burden AUC train | Burden AUC val |\n|---|---|---|---|---|---|---|---|---|")
    for g in grids:
        df, _ = DATA[g]
        v = df[df.valid]
        for name, tau in thresholds(df).items():
            zz = v.s > tau
            tr = v.split == "train"
            eye = v.assign(zz=zz).groupby(["key", "split", "progressed"], as_index=False).agg(b=("zz", "mean"))
            auc = {s: roc_auc_score(eye[eye.split == s].progressed, eye[eye.split == s].b) for s in ("train", "val")}
            ps, pp = zz[tr & v.stable].mean(), zz[tr & ~v.stable].mean()
            add(f"| {g}×{g} | {name} | {tau:.3f} | {100 * ps:.2f}% | {100 * pp:.2f}% | {pp / ps:.2f} | {100 * (eye[eye.split == 'train'].b == 0).mean():.0f}% | {auc['train']:.3f} | {auc['val']:.3f} |")
    add("")
    df, _ = DATA[12]
    v = df[df.valid & (df.split == "train")]
    add("Which lesion class carries the signal (12×12, training; label = any increase in that class alone):\n")
    add("| Class | Worsened cells: stable | Worsened cells: progressed | Ratio | Burden AUC |\n|---|---|---|---|---|")
    for k in CFG["labels"]["lesion_classes"]:
        zz = v[f"d_{k}"] > 0
        eye = v.assign(zz=zz).groupby(["key", "progressed"], as_index=False).agg(b=("zz", "mean"))
        ps, pp = zz[v.stable].mean(), zz[~v.stable].mean()
        add(f"| {k} | {100 * ps:.2f}% | {100 * pp:.2f}% | {pp / ps:.2f} | {roc_auc_score(eye.progressed, eye.b):.3f} |")
    add("")


def model_section(g, variant):
    df, eyes = DATA[g]
    tau = thresholds(df)[variant]
    set_label(df, eyes, tau)
    trm = ((df.split == "train") & df.valid).to_numpy()
    tr = df[trm]
    spec = fit_features(tr)
    phi, z, ns, w = transform(tr, spec), tr.zz.to_numpy(), tr.nsum.to_numpy(), patient_weights(tr)
    base = float(np.sum(w * z) / np.sum(w))
    rng = np.random.default_rng(0)
    train_keys = [e["key"] for e in eyes if e["split"] == "train"]
    tune_keys = set(rng.choice(train_keys, size=min(300, len(train_keys)), replace=False))
    phi_eye = {e["key"]: transform(df.loc[e["idx"]], spec) for e in eyes if e["split"] == "val" or e["key"] in tune_keys}

    add(f"### {g}×{g}, label rule *{variant}* (τ = {tau:.3f}, training prevalence {100 * base:.2f}%)\n")
    add("| Model | J | Validation Brier ± SE | Skill | Mean predicted (observed) | Any-worsening AUC |\n|---|---|---|---|---|---|")
    res, fits = {}, {}

    def row(name, beta, J, centred=False):
        ev = evaluate(df, eyes, phi_eye, beta, J, base, centred)
        res[name], fits[name] = ev, (beta, J, centred)
        add(f"| {name} | {J:+.3f} | {ev['brier']:.5f} ± {ev['se']:.5f} | {ev['skill']:+.4f} | {100 * ev['mean_p']:.1f}% ({100 * ev['mean_z']:.1f}%) | {ev['auc_any']:.3f} |")

    for J in J_GRID:
        f = fit_pseudolikelihood(phi, z, ns, w, L2, J_fixed=J)
        row("independent (J = 0)" if J == 0 else f"J held at {J:g}", f.beta, J)
    f = fit_pseudolikelihood(phi, z, ns, w, L2)
    row("proposal: J fitted freely", f.beta, f.J)
    bc, Jc = fit_centred(phi, z, ns, w, train_adjacency(eyes), L2, fits["independent (J = 0)"][0])
    row("centred form, J fitted", bc, Jc, centred=True)
    add("")

    held = {k: v for k, v in res.items() if k.startswith("J held")}
    best = min(held, key=lambda k: held[k]["brier"])
    add(f"Best held coupling on validation Brier: **{best}** (skill {res[best]['skill']:+.4f} against {res['independent (J = 0)']['skill']:+.4f} for the independent model).\n")
    add("Read-out (constant c added to every field, tuned on 300 training eyes for Dice; lowest-energy map found exactly):\n")
    add("| Model | c | Dice, all eyes | Dice, eyes with observed worsening | Predicted maps empty | Predicted burden (observed) |\n|---|---|---|---|---|---|")
    dec = {}
    for name in ("independent (J = 0)", best):
        beta, J, centred = fits[name]
        d = decode(df, eyes, phi_eye, beta, J, centred, tune_keys)
        dec[name] = d
        add(f"| {name} | {d['c']:g} | {d['dice_all']:.3f} | {d['dice_nonempty']:.3f} | {100 * d['pred_empty']:.0f}% | {100 * d['pred_burden']:.1f}% ({100 * d['obs_burden']:.1f}%) |")
    diff = (dec[best]["per_patient"] - dec["independent (J = 0)"]["per_patient"]).to_numpy()
    ps = paired_summary(diff, n_boot=5000, seed=1)
    add("")
    add(f"Spatial minus independent, Dice on all eyes, per patient: {ps['mean_diff']:+.3f} (95% CI {ps['ci95_low']:+.3f} to {ps['ci95_high']:+.3f}; Wilcoxon p = {ps['wilcoxon_p']:.2f}; {ps['n_patients']} validation patients).\n")
    STORE[f"g{g}_{variant}"] = {"tau": tau, "models": res, "best_held": best,
                               "decode": {k: {a: b for a, b in v.items() if a != "per_patient"} for k, v in dec.items()}, "paired": ps}


if __name__ == "__main__":
    grids = sorted({g for g, _ in RUNS})
    DATA = {g: load_grid(g) for g in grids}
    add("# Prototype fixes (validation only, exploratory)\n")
    add("Generated by `scripts/09_prototype_fixes.py`. Training and validation rows only; the test set is not read. L2 strength fixed at 0.01. These numbers guide a design decision; they are not results.\n")
    label_section(grids)
    add("## B–D. Model, read-out and endpoints\n")
    for g, variant in RUNS:
        model_section(g, variant)
    (PROJECT_ROOT / "results" / "prototype_fixes.md").write_text("\n".join(OUT) + "\n", encoding="utf-8")
    (PROJECT_ROOT / "results" / "prototype_fixes.json").write_text(json.dumps(STORE, indent=1), encoding="utf-8")
