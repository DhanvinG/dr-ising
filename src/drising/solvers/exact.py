"""Exact minimum of the Ising energy: the reference both heuristics are judged against."""
from __future__ import annotations

import itertools

import numpy as np

from ..ising import Graph, energy


def brute_force(h: np.ndarray, J: float, g: Graph):
    """Enumerate all 2^n configurations (n <= 22)."""
    if g.n > 22:
        raise ValueError("brute force is limited to n <= 22")
    best_e, best_z = np.inf, None
    for bits in itertools.product((0, 1), repeat=g.n):
        z = np.array(bits, dtype=np.float64)
        e = energy(z, h, J, g)
        if e < best_e - 1e-12:
            best_e, best_z = e, z
    return best_z.astype(np.int8), float(best_e)


def min_cut(h: np.ndarray, J: float, g: Graph):
    """Global minimum by max-flow / min-cut. Valid only when J * w_ij >= 0.

    -c z_i z_j = (c/2) [z_i != z_j] - (c/2) z_i - (c/2) z_j      (c = J w_ij >= 0)
    so  E(z) = sum_i u_i z_i + sum_(i,j) (c_ij / 2) [z_i != z_j],
        u_i = -h_i - (J / 2) * sum_j w_ij.
    """
    import maxflow

    if J < 0 and g.w.size and np.any(g.w > 0):
        raise ValueError("min-cut needs J >= 0 (submodular energy)")
    u = -np.asarray(h, dtype=np.float64) - 0.5 * J * g.neighbour_sum(np.ones(g.n))
    graph = maxflow.Graph[float](g.n, len(g.ei))
    graph.add_nodes(g.n)
    for i in range(g.n):
        # segment 1 (sink side) <=> z_i = 1, which costs the source capacity
        if u[i] >= 0:
            graph.add_tedge(i, u[i], 0.0)
        else:
            graph.add_tedge(i, 0.0, -u[i])
    for i, j, w in zip(g.ei, g.ej, g.w):
        c = 0.5 * J * w
        graph.add_edge(int(i), int(j), c, c)
    graph.maxflow()
    z = np.array([graph.get_segment(i) for i in range(g.n)], dtype=np.int8)
    return z, energy(z, h, J, g)


def solve_exact(h: np.ndarray, J: float, g: Graph):
    """Exact optimum: min-cut when J >= 0, brute force for small n otherwise."""
    if J >= 0:
        return min_cut(h, J, g)
    if g.n <= 22:
        return brute_force(h, J, g)
    raise NotImplementedError(
        "J < 0 with n > 22: the energy is not submodular; add the integer-programme fallback before using this case"
    )
