"""Conditional Ising model on a grid of retinal regions.

Energy (proposal Eq. 1 / Eq. 4), with z_i in {0, 1}:

    E(z | X, c) = - sum_i h_i z_i  -  J * sum_{(i,j) in N} w_ij z_i z_j

Each neighbouring pair is counted once. h_i = beta . phi_i.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy.optimize import minimize
from scipy.special import expit


# --------------------------------------------------------------------------- graph
@dataclass(frozen=True)
class Graph:
    """Neighbour graph over the valid cells of one eye."""

    n: int
    ei: np.ndarray  # (m,) int64, i < j
    ej: np.ndarray  # (m,) int64
    w: np.ndarray  # (m,) float64
    # CSR adjacency (both directions) for fast local-field updates
    indptr: np.ndarray
    indices: np.ndarray
    data: np.ndarray

    def neighbour_sum(self, z: np.ndarray) -> np.ndarray:
        """n_i = sum_j w_ij z_j."""
        out = np.zeros(self.n)
        np.add.at(out, self.ei, self.w * z[self.ej])
        np.add.at(out, self.ej, self.w * z[self.ei])
        return out


def grid_graph(valid: np.ndarray, w_orth: float = 1.0, w_diag: float = 2 ** -0.5) -> Graph:
    """8-neighbour graph over the True cells of a (g, g) mask.

    Variables are numbered in row-major order over valid cells only.
    """
    valid = np.asarray(valid, dtype=bool)
    g_r, g_c = valid.shape
    idx = -np.ones(valid.shape, dtype=np.int64)
    idx[valid] = np.arange(valid.sum())
    ei, ej, w = [], [], []
    # forward half of the 8-neighbourhood so each pair appears once
    for dr, dc, wt in ((0, 1, w_orth), (1, 0, w_orth), (1, 1, w_diag), (1, -1, w_diag)):
        for r in range(g_r):
            rr = r + dr
            if rr >= g_r:
                continue
            for c in range(g_c):
                cc = c + dc
                if cc < 0 or cc >= g_c:
                    continue
                a, b = idx[r, c], idx[rr, cc]
                if a >= 0 and b >= 0:
                    ei.append(min(a, b))
                    ej.append(max(a, b))
                    w.append(wt)
    return make_graph(int(valid.sum()), np.array(ei, dtype=np.int64), np.array(ej, dtype=np.int64), np.array(w))


def make_graph(n: int, ei: np.ndarray, ej: np.ndarray, w: np.ndarray) -> Graph:
    ei = np.asarray(ei, dtype=np.int64)
    ej = np.asarray(ej, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    rows = np.concatenate([ei, ej])
    cols = np.concatenate([ej, ei])
    vals = np.concatenate([w, w])
    order = np.argsort(rows, kind="stable")
    rows, cols, vals = rows[order], cols[order], vals[order]
    indptr = np.zeros(n + 1, dtype=np.int64)
    np.add.at(indptr, rows + 1, 1)
    indptr = np.cumsum(indptr)
    return Graph(n, ei, ej, w, indptr, cols.astype(np.int64), vals)


# -------------------------------------------------------------------------- energy
def energy(z: np.ndarray, h: np.ndarray, J: float, g: Graph) -> float:
    z = np.asarray(z, dtype=np.float64)
    return float(-(h @ z) - J * np.sum(g.w * z[g.ei] * z[g.ej]))


def energies(Z: np.ndarray, h: np.ndarray, J: float, g: Graph) -> np.ndarray:
    """Energy of every row of Z (many configurations at once)."""
    Z = np.asarray(Z, dtype=np.float64)
    return -(Z @ h) - J * np.sum(g.w * Z[:, g.ei] * Z[:, g.ej], axis=1)


def to_spin(h: np.ndarray, J: float, g: Graph):
    """Exact change of variables z = (r + 1) / 2, r in {-1, +1}.

    Returns (h_spin, K, const) with
        E = - h_spin . r  -  sum_{i<j} K_ij r_i r_j  +  const
    where K is a dense symmetric matrix with zero diagonal.
    """
    s = g.neighbour_sum(np.ones(g.n))  # sum_j w_ij
    h_spin = h / 2.0 + J * s / 4.0
    K = np.zeros((g.n, g.n))
    K[g.ei, g.ej] = J * g.w / 4.0
    K[g.ej, g.ei] = J * g.w / 4.0
    const = -(h.sum() / 2.0 + J * g.w.sum() / 4.0)
    return h_spin, K, const


def spin_energy(r: np.ndarray, h_spin: np.ndarray, K: np.ndarray, const: float) -> float:
    r = np.asarray(r, dtype=np.float64)
    return float(-(h_spin @ r) - 0.5 * (r @ K @ r) + const)


def to_qubo(h: np.ndarray, J: float, g: Graph):
    """E(z) = z^T Q z + v . z with symmetric Q (zero diagonal)."""
    Q = np.zeros((g.n, g.n))
    Q[g.ei, g.ej] = -J * g.w / 2.0
    Q[g.ej, g.ei] = -J * g.w / 2.0
    return Q, -np.asarray(h, dtype=np.float64)


# ------------------------------------------------------------ pseudolikelihood fit
@dataclass
class IsingFit:
    beta: np.ndarray  # (d,) coefficients on phi (phi must contain its own intercept column)
    J: float
    l2: float
    converged: bool
    loss: float

    def local_field(self, phi: np.ndarray) -> np.ndarray:
        return phi @ self.beta


def fit_pseudolikelihood(
    phi: np.ndarray,
    z: np.ndarray,
    nsum: np.ndarray,
    weight: np.ndarray,
    l2: float,
    fit_J: bool = True,
    penalise: np.ndarray | None = None,
    J_fixed: float | None = None,
) -> IsingFit:
    """Regularised maximum pseudolikelihood.

    For z in {0,1} the site conditional is
        P(z_i = 1 | z_-i) = sigmoid(h_i + J * n_i),   n_i = sum_j w_ij z_j,
    so the fit is a weighted logistic regression of z_i on [phi_i, n_i].
    With fit_J=False the n_i column is dropped (the J = 0 ablation): the same
    code path, the same features, the same weights.

    phi      (N, d)  baseline-only features, including a constant column
    z        (N,)    observed worsening labels
    nsum     (N,)    weighted sum of the *observed* neighbour labels
    weight   (N,)    sample weights (each patient equal total weight)
    penalise (d,)    bool mask of coefficients under the L2 penalty
                     (default: all but constant columns). J is not penalised.
    """
    phi = np.asarray(phi, dtype=np.float64)
    z = np.asarray(z, dtype=np.float64)
    wgt = np.asarray(weight, dtype=np.float64)
    wgt = wgt / wgt.sum()
    d = phi.shape[1]
    if penalise is None:
        penalise = phi.std(axis=0) > 0
    pen = penalise.astype(np.float64)

    if J_fixed is not None:          # coupling held at a given value; only beta is fitted
        fit_J = False
    J_const = 0.0 if J_fixed is None else float(J_fixed)

    def unpack(theta):
        return theta[:d], (theta[d] if fit_J else J_const)

    def fun(theta):
        beta, J = unpack(theta)
        eta = phi @ beta + J * nsum
        # log(1 + e^eta) - z * eta, numerically stable
        loss = np.sum(wgt * (np.logaddexp(0.0, eta) - z * eta)) + 0.5 * l2 * np.sum(pen * beta * beta)
        resid = wgt * (expit(eta) - z)
        grad_beta = phi.T @ resid + l2 * pen * beta
        if fit_J:
            return loss, np.concatenate([grad_beta, [resid @ nsum]])
        return loss, grad_beta

    theta0 = np.zeros(d + (1 if fit_J else 0))
    res = minimize(fun, theta0, jac=True, method="L-BFGS-B", options={"maxiter": 5000, "ftol": 1e-12, "gtol": 1e-9})
    beta, J = unpack(res.x)
    return IsingFit(beta=beta.copy(), J=float(J), l2=l2, converged=bool(res.success), loss=float(res.fun))


def pl_objective(phi, z, nsum, weight, beta, J, l2, penalise=None) -> float:
    """Value of the penalised negative log pseudolikelihood (used by tests)."""
    wgt = np.asarray(weight, dtype=np.float64)
    wgt = wgt / wgt.sum()
    if penalise is None:
        penalise = phi.std(axis=0) > 0
    eta = phi @ beta + J * nsum
    return float(np.sum(wgt * (np.logaddexp(0.0, eta) - z * eta)) + 0.5 * l2 * np.sum(penalise * beta * beta))


# ------------------------------------------------------------------- Gibbs sampler
@njit(cache=False)
def _gibbs(h, J, indptr, indices, data, burn_in, keep, seed):
    np.random.seed(seed)
    n = h.shape[0]
    z = np.zeros(n, dtype=np.int8)
    for i in range(n):
        if np.random.random() < 0.5:
            z[i] = 1
    field = h.copy()
    for i in range(n):
        if z[i] == 1:
            for p in range(indptr[i], indptr[i + 1]):
                field[indices[p]] += J * data[p]
    acc = np.zeros(n)
    for sweep in range(burn_in + keep):
        for i in range(n):  # systematic scan at temperature 1
            p1 = 1.0 / (1.0 + np.exp(-field[i]))
            new = 1 if np.random.random() < p1 else 0
            if new != z[i]:
                delta = J * (new - z[i])
                for p in range(indptr[i], indptr[i + 1]):
                    field[indices[p]] += delta * data[p]
                z[i] = new
        if sweep >= burn_in:
            for i in range(n):
                acc[i] += z[i]
    return acc / max(keep, 1), z


def gibbs_marginals(h, J, g: Graph, chains=4, burn_in=1000, retained_total=10000, seed=0) -> np.ndarray:
    """Marginal P(z_i = 1) under the model, as specified for validation.

    `retained_total` configurations are kept in total, split evenly over chains.
    """
    keep = retained_total // chains
    h = np.ascontiguousarray(h, dtype=np.float64)
    out = np.zeros(g.n)
    for c in range(chains):
        out += _gibbs(h, float(J), g.indptr, g.indices, g.data, burn_in, keep, seed * 1000 + c)[0]
    return out / chains


def gibbs_sample(h, J, g: Graph, sweeps=300, seed=0) -> np.ndarray:
    """One configuration drawn (approximately) from the model; used for synthetic tests."""
    h = np.ascontiguousarray(h, dtype=np.float64)
    return _gibbs(h, float(J), g.indptr, g.indices, g.data, sweeps, 0, seed)[1]
