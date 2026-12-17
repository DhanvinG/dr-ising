"""Monte Carlo comparator: randomised single-site Glauber simulated annealing.

Works directly on z in {0,1}. With local field f_i = h_i + J * sum_j w_ij z_j,
flipping site i changes the energy by  dE = -f_i (0 -> 1)  or  +f_i (1 -> 0),
and the Glauber rule accepts the flip with probability 1 / (1 + exp(beta * dE)).
The inverse temperature rises geometrically from beta0 to beta1 over a chain.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from numba import njit

from ..ising import Graph


@njit(cache=False)
def _start(h, J, indptr, indices, data, seed):
    """Random start: the configuration, its local fields and its energy."""
    np.random.seed(seed)
    n = h.shape[0]
    z = np.zeros(n, dtype=np.int8)
    f = h.copy()
    e = 0.0
    for i in range(n):  # random start
        if np.random.random() < 0.5:
            z[i] = 1
    for i in range(n):
        if z[i] == 1:
            e -= h[i]
            for p in range(indptr[i], indptr[i + 1]):
                j = indices[p]
                f[j] += J * data[p]
                if j > i and z[j] == 1:
                    e -= J * data[p]
    return z, f, e


@njit(cache=False)
def _sweeps(J, indptr, indices, data, z, f, e, best_z, best_e, n_sweeps, beta, ratio):
    """`n_sweeps` sweeps in place, beta multiplied by `ratio` after each; returns (energy, best energy)."""
    n = z.shape[0]
    for _sweep in range(n_sweeps):
        for _k in range(n):
            i = np.random.randint(n)
            d_e = f[i] if z[i] == 1 else -f[i]
            x = beta * d_e
            if x > 50.0:
                accept = False
            elif x < -50.0:
                accept = True
            else:
                accept = np.random.random() < 1.0 / (1.0 + np.exp(x))
            if accept:
                step = -1.0 if z[i] == 1 else 1.0
                z[i] = 1 - z[i]
                e += d_e
                for p in range(indptr[i], indptr[i + 1]):
                    f[indices[p]] += step * J * data[p]
                if e < best_e - 1e-12:
                    best_e = e
                    best_z[:] = z
        beta *= ratio
    return e, best_e


@njit(cache=False)
def _anneal(h, J, indptr, indices, data, n_sweeps, beta0, beta1, seed):
    """One annealing run of a fixed number of sweeps."""
    z, f, e = _start(h, J, indptr, indices, data, seed)
    best_z = z.copy()
    ratio = 1.0
    if n_sweeps > 1:
        ratio = (beta1 / beta0) ** (1.0 / (n_sweeps - 1))
    e, best_e = _sweeps(J, indptr, indices, data, z, f, e, best_z, e, n_sweeps, beta0, ratio)
    return best_z, best_e


CHECKS_PER_RUN = 64        # clock readings in one clock-driven run


def _anneal_until(h, J, indptr, indices, data, sweeps_hint, beta0, beta1, seed, t_end):
    """One annealing run whose schedule follows the clock and ends at `t_end`.

    The position in the schedule, s in [0, 1], is the share of the allotted time
    that has passed, read from the clock about CHECKS_PER_RUN times a run; the
    inverse temperature is beta0 * (beta1 / beta0) ** s. Between readings s
    advances at the speed seen so far. A run on a slower machine therefore makes
    fewer sweeps but still goes through the whole schedule, and is never cut off
    part-way. `sweeps_hint` is only the first guess of how many sweeps will fit.
    Returns (best configuration, best energy, sweeps made).
    """
    z, f, e = _start(h, J, indptr, indices, data, seed)
    best_z, best_e = z.copy(), e
    t_start = time.perf_counter()
    span = max(t_end - t_start, 1e-9)
    log_r = np.log(beta1 / beta0)
    done, s, total, k = 0, 0.0, float(max(sweeps_hint, 1)), 0
    while s < 1.0:
        left = max((1.0 - s) * total, 1.0)                           # sweeps expected in the rest of the run
        # one sweep first, then at most four times the last block: a wrong first guess cannot overrun the slot
        k = int(max(1, min(total / CHECKS_PER_RUN, left, 4 * k)))
        e, best_e = _sweeps(J, indptr, indices, data, z, f, e, best_z, best_e, k, beta0 * np.exp(log_r * s),
                            np.exp(log_r * (1.0 - s) / left))
        done += k
        s = (time.perf_counter() - t_start) / span
        if s > 0.0:
            total = done / s
    return best_z, float(best_e), done


@dataclass
class SolveResult:
    z: np.ndarray
    energy: float
    time_to_best: float  # seconds from solver start to the end of the restart that found the best
    elapsed: float
    restarts: int
    work: int  # sweeps (MC) or integration steps x agents (SB)
    trace: list = field(default_factory=list)  # (seconds, best energy so far)


def warm_up():
    """Trigger JIT compilation so it is excluded from timing."""
    h = np.zeros(4)
    args = (h, 0.0, np.array([0, 1, 2, 3, 4]), np.array([1, 0, 3, 2]), np.ones(4))
    _anneal(*args, 2, 0.1, 1.0, 0)
    _anneal_until(*args, 2, 0.1, 1.0, 0, time.perf_counter() + 0.002)


def default_betas(h: np.ndarray, J: float, g: Graph) -> tuple[float, float]:
    """Schedule endpoints scaled to the instance's field range (tuned further on validation)."""
    span = np.abs(h) + abs(J) * g.neighbour_sum(np.ones(g.n))
    scale = max(float(np.max(span)), 1e-9)
    # smallest energy gap worth resolving; capped so one near-zero field cannot freeze the schedule early
    floor = max(float(np.min(np.abs(h)[np.abs(h) > 0], initial=scale)), 0.01 * scale)
    return 0.1 / scale, 10.0 / floor


def solve(
    h: np.ndarray,
    J: float,
    g: Graph,
    budget_s: float,
    seed: int,
    sweeps_per_restart: int = 200,
    beta0: float | None = None,
    beta1: float | None = None,
    runs: int | None = None,
    tail_s: float = 0.0,
) -> SolveResult:
    """Annealing runs inside a wall-clock budget; the lowest-energy configuration is kept.

    runs=None   runs of a fixed `sweeps_per_restart` sweeps, restarted until the
                budget is spent (a restart starts only if it is expected to finish).
    runs=R      the budget is cut into R equal slots and each run's schedule follows
                the clock to the end of its slot, less `tail_s` kept back for
                finishing (see _anneal_until). `sweeps_per_restart` is then only a
                first guess of how many sweeps fit.
    """
    h = np.ascontiguousarray(h, dtype=np.float64)
    if beta0 is None or beta1 is None:
        b0, b1 = default_betas(h, J, g)
        beta0 = b0 if beta0 is None else beta0
        beta1 = b1 if beta1 is None else beta1
    rng = np.random.SeedSequence(seed)
    best_z, best_e, t_best = None, np.inf, 0.0
    trace, restarts, longest = [], 0, 0.0
    work = 0
    t0 = time.perf_counter()
    while True:
        t_start = time.perf_counter() - t0
        s = int(rng.spawn(1)[0].generate_state(1)[0] % (2**31 - 1))
        if runs is None:
            if restarts > 0 and t_start + longest > budget_s:
                break
            z, e = _anneal(h, float(J), g.indptr, g.indices, g.data, sweeps_per_restart, beta0, beta1, s)
            done = sweeps_per_restart
        else:
            if restarts >= runs:
                break
            slot_end = (restarts + 1) * budget_s / runs - tail_s
            z, e, done = _anneal_until(h, float(J), g.indptr, g.indices, g.data, sweeps_per_restart, beta0, beta1, s, t0 + slot_end)
        t_end = time.perf_counter() - t0
        longest = max(longest, t_end - t_start)
        restarts += 1
        work += done
        if e < best_e - 1e-12:
            best_z, best_e, t_best = z, float(e), t_end
            trace.append((t_end, best_e))
    return SolveResult(best_z, best_e, t_best, time.perf_counter() - t0, restarts, work, trace)
