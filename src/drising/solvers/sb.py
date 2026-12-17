"""Quantum-inspired comparator: simulated bifurcation (simulated-bifurcation 2.0.0).

The problem is handed over in Ising spins r in {-1,+1} through the exact
mapping z = (r + 1) / 2 (ising.to_spin), in double precision, and solved through
the package's Ising object. (The package's higher-level `minimize` fails on
double-precision input in 2.0.0, so it is not used.) The package's own energy
value is never trusted: every returned configuration is mapped back to z, its
energy recomputed with our energy function, and the lowest one kept.
"""
from __future__ import annotations

import time

import numpy as np
import simulated_bifurcation as sb
import torch

from ..ising import Graph, energies, to_spin
from .glauber_sa import SolveResult


def configure(threads: int = 1) -> None:
    torch.set_num_threads(threads)


def build(h: np.ndarray, J: float, g: Graph, device: str = "cpu"):
    """Convert the instance once; construction is excluded from solver timing for both solvers."""
    h_spin, K, _ = to_spin(h, J, g)
    # E = -h_spin . r - (1/2) r^T K r  + const   ->   polynomial  r^T Q r + l . r  with  Q = -K / 2,  l = -h_spin
    poly = sb.build_model(torch.as_tensor(-0.5 * K), torch.as_tensor(-h_spin), dtype=torch.float64, device=device)
    return poly.to_ising(domain="spin")


DEFAULT_ENV = dict(sb.get_env())


def set_peak(max_steps: int, peak_fraction: float) -> None:
    """Stretch the package's pump schedule so pressure reaches 1 at peak_fraction * max_steps."""
    sb.set_env(time_step=DEFAULT_ENV["time_step"],
               pressure_slope=1.0 / (DEFAULT_ENV["time_step"] * peak_fraction * max_steps),
               heat_coefficient=DEFAULT_ENV["heat_coefficient"])


def reset_env() -> None:
    sb.set_env(**DEFAULT_ENV)


def warm_up(device: str = "cpu") -> None:
    Q = torch.zeros((4, 4), dtype=torch.float64)
    Q[0, 1] = Q[1, 0] = -0.5
    poly = sb.build_model(Q, torch.tensor([-1.0, 0.5, 0.2, -0.1], dtype=torch.float64), dtype=torch.float64, device=device)
    poly.to_ising(domain="spin").minimize(agents=8, max_steps=50, verbose=False, early_stopping=False)


def solve(
    h: np.ndarray,
    J: float,
    g: Graph,
    budget_s: float,
    seed: int,
    model=None,
    agents: int = 64,
    max_steps: int = 500,
    mode: str = "ballistic",
    heated: bool = False,
    device: str = "cpu",
    peak_fraction: float | None = None,
) -> SolveResult:
    """Restart SB runs until the wall-clock budget is spent; keep the lowest-energy configuration.

    peak_fraction: if given, the pump ("pressure") is set to reach its maximum at this
    fraction of each run. The package default reaches it at step 1000 whatever the run length.
    """
    if model is None:
        model = build(h, J, g, device)
    if peak_fraction is not None:
        set_peak(max_steps, peak_fraction)
    torch.manual_seed(seed)
    best_z, best_e, t_best = None, np.inf, 0.0
    trace, restarts, longest = [], 0, 0.0
    t0 = time.perf_counter()
    while True:
        t_start = time.perf_counter() - t0
        if restarts > 0 and t_start + longest > budget_s:
            break
        spins = model.minimize(
            agents=agents, max_steps=max_steps, mode=mode, heated=heated,
            verbose=False, early_stopping=False, timeout=max(budget_s - t_start, 1e-3),
        )                                                  # (n, agents), entries -1 / +1
        Z = (spins.detach().cpu().numpy().T > 0).astype(np.float64)   # z = (r + 1) / 2, one row per agent
        e_all = energies(Z, h, J, g)
        k = int(np.argmin(e_all))
        z, e = Z[k].astype(np.int8), float(e_all[k])
        t_end = time.perf_counter() - t0
        longest = max(longest, t_end - t_start)
        restarts += 1
        if e < best_e - 1e-12:
            best_z, best_e, t_best = z, float(e), t_end
            trace.append((t_end, best_e))
    return SolveResult(best_z, best_e, t_best, time.perf_counter() - t0, restarts, restarts * max_steps * agents, trace)
