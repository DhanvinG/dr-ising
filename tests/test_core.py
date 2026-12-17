import numpy as np
import pytest
from scipy.special import expit

from drising import metrics
from drising.ising import (
    energy,
    fit_pseudolikelihood,
    gibbs_marginals,
    gibbs_sample,
    grid_graph,
    pl_objective,
    spin_energy,
    to_qubo,
    to_spin,
)
from drising.solvers import exact, glauber_sa


def random_instance(rng, g_side=4, drop=3, J=None):
    valid = np.ones((g_side, g_side), dtype=bool)
    valid.flat[rng.choice(g_side * g_side, size=drop, replace=False)] = False
    g = grid_graph(valid)
    h = rng.normal(-1.0, 1.5, size=g.n)
    J = rng.uniform(0.0, 1.5) if J is None else J
    return h, J, g


def test_grid_graph_counts_and_weights():
    g = grid_graph(np.ones((3, 3), dtype=bool))
    assert g.n == 9
    assert np.isclose(g.w, 1.0).sum() == 12  # orthogonal pairs
    assert np.isclose(g.w, 2**-0.5).sum() == 8  # diagonal pairs
    assert np.all(g.ei < g.ej)
    # centre cell touches all 8 others: 4 orthogonal + 4 diagonal
    assert np.isclose(g.neighbour_sum(np.ones(9))[4], 4 + 4 * 2**-0.5)


def test_invalid_cells_are_removed():
    valid = np.ones((3, 3), dtype=bool)
    valid[1, 1] = False
    g = grid_graph(valid)
    assert g.n == 8
    assert len(g.ei) == 20 - 8  # the centre's 8 pairs are gone


def test_spin_and_qubo_forms_match_energy():
    rng = np.random.default_rng(0)
    for _ in range(20):
        h, J, g = random_instance(rng)
        J = J * rng.choice([-1, 1])
        h_s, K, const = to_spin(h, J, g)
        Q, v = to_qubo(h, J, g)
        for _ in range(10):
            z = rng.integers(0, 2, size=g.n)
            e = energy(z, h, J, g)
            assert np.isclose(e, spin_energy(2 * z - 1, h_s, K, const))
            assert np.isclose(e, z @ Q @ z + v @ z)


def test_min_cut_equals_brute_force():
    rng = np.random.default_rng(1)
    for _ in range(25):
        h, J, g = random_instance(rng)
        z_bf, e_bf = exact.brute_force(h, J, g)
        z_mc, e_mc = exact.min_cut(h, J, g)
        assert np.isclose(e_bf, e_mc), (e_bf, e_mc)


def test_min_cut_rejects_negative_coupling():
    rng = np.random.default_rng(2)
    h, _, g = random_instance(rng)
    with pytest.raises(ValueError):
        exact.min_cut(h, -0.5, g)


def test_glauber_annealing_reaches_the_optimum():
    rng = np.random.default_rng(3)
    glauber_sa.warm_up()
    for k in range(5):
        h, J, g = random_instance(rng, g_side=12, drop=10)
        _, e_star = exact.min_cut(h, J, g)
        res = glauber_sa.solve(h, J, g, budget_s=0.3, seed=k)
        assert np.isclose(res.energy, energy(res.z, h, J, g))  # incremental energy is right
        assert res.energy <= e_star + 1e-8 + 0.0 * res.restarts, (res.energy, e_star)
        assert res.elapsed < 0.3 + 0.1


def test_gibbs_marginals_without_coupling_are_sigmoid():
    rng = np.random.default_rng(4)
    h, _, g = random_instance(rng, g_side=6, drop=4)
    p = gibbs_marginals(h, 0.0, g, seed=1)
    assert np.max(np.abs(p - expit(h))) < 0.03


def test_pseudolikelihood_gradient_and_recovery():
    rng = np.random.default_rng(5)
    side, eyes, d = 8, 600, 3
    g = grid_graph(np.ones((side, side), dtype=bool))
    beta_true = np.array([-2.0, 1.0, -0.7])
    J_true = 0.6
    phis, zs, ns = [], [], []
    for e in range(eyes):
        phi = np.column_stack([np.ones(g.n), rng.normal(size=(g.n, d - 1))])
        z = gibbs_sample(phi @ beta_true, J_true, g, sweeps=200, seed=e).astype(float)
        phis.append(phi), zs.append(z), ns.append(g.neighbour_sum(z))
    phi, z, nsum = np.vstack(phis), np.concatenate(zs), np.concatenate(ns)
    wgt = np.ones(len(z))

    fit = fit_pseudolikelihood(phi, z, nsum, wgt, l2=1e-6)
    assert fit.converged
    assert np.allclose(fit.beta, beta_true, atol=0.12), fit.beta
    assert abs(fit.J - J_true) < 0.06, fit.J

    # the fitted point is a minimum: nudging any parameter increases the objective
    base = pl_objective(phi, z, nsum, wgt, fit.beta, fit.J, 1e-6)
    for k in range(d):
        for s in (-1e-3, 1e-3):
            b = fit.beta.copy()
            b[k] += s
            assert pl_objective(phi, z, nsum, wgt, b, fit.J, 1e-6) >= base - 1e-12
    for s in (-1e-3, 1e-3):
        assert pl_objective(phi, z, nsum, wgt, fit.beta, fit.J + s, 1e-6) >= base - 1e-12

    # ablation: same data, J forced to 0 -> coupling leaks into nothing, J stays exactly 0
    fit0 = fit_pseudolikelihood(phi, z, nsum, wgt, l2=1e-6, fit_J=False)
    assert fit0.J == 0.0 and fit0.loss > fit.loss


def test_dice_conventions():
    e = np.zeros(5)
    one = np.array([1, 0, 0, 0, 0])
    assert metrics.dice(e, e) == 1.0
    assert metrics.dice(one, e) == 0.0 and metrics.dice(e, one) == 0.0
    assert metrics.dice(one, one) == 1.0
    assert np.isclose(metrics.dice([1, 1, 0, 0], [1, 0, 1, 0]), 0.5)
    assert np.isclose(metrics.hamming([1, 1, 0, 0], [1, 0, 1, 0]), 0.5)
    assert np.isclose(metrics.burden_error([1, 1, 1, 0], [1, 0, 0, 0]), 0.5)


def test_simulated_bifurcation_matches_our_energy_and_finds_the_optimum():
    from drising.solvers import sb

    sb.configure(threads=1)
    sb.warm_up()
    rng = np.random.default_rng(6)
    hits = 0
    for k in range(5):
        h, J, g = random_instance(rng, g_side=8, drop=6)
        _, e_star = exact.min_cut(h, J, g)
        res = sb.solve(h, J, g, budget_s=0.5, seed=k)
        assert res.z.shape == (g.n,) and set(np.unique(res.z)) <= {0, 1}
        assert np.isclose(res.energy, energy(res.z, h, J, g))
        assert res.energy >= e_star - 1e-8          # nothing can beat the exact optimum
        assert res.elapsed < 0.5 + 0.25
        hits += np.isclose(res.energy, e_star, atol=1e-8)
    assert hits >= 3, f"SB reached the optimum on only {hits}/5 small instances"
