"""Experiment 2 -- Reference American Put Price via the Volterra Integral
Equation (paper Section 5, Theorem 7, Eq. 10-11; numerical evidence Section 11).

Solves the exercise boundary b(t) for the base case (K=100, S0=100, nu=20,
r=5%, one dividend D=2 at d=0.5, T=1) and the single-dividend cases of
Table 3/4, computes the early-exercise-premium reference price, identifies
the dead zone, and cross-checks the base-case price against an independent
Crank-Nicolson/Brennan-Schwartz PDE solve in variance time (Section 11).
Run with: python -m exp.exp2
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.bachelier import DividendSchedule, exercise_windows
from src.integral_equation import european_put, pde_reference_price, price, solve_boundary

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Paper reference values (Section 11) for the single-dividend cases, keyed by label.
PAPER_REFERENCE_PRICE = {
    "S0=80": 20.61312,
    "S0=90": 12.75462,
    "D=0": 6.04317,
    "base": 6.87210,
    "D=0.1": 6.07377,
    "S0=110": 3.15406,
    "D=6": 8.90584,
    "r=1%": 8.52053,
}
PAPER_EUROPEAN_BASE = 6.40764  # Section 11, base case
PAPER_DEAD_ZONE = (0.104, 0.5)  # Section 11, base case


def _dead_zones(K: float, r: float, T: float, div: DividendSchedule) -> list[tuple[float, float]]:
    """Dead zones are the gaps between [0, T] and the exercise windows."""
    windows = sorted(exercise_windows(K, r, T, div), key=lambda w: w.a)
    gaps = []
    cursor = 0.0
    for w in windows:
        if w.a - cursor > 1e-9:
            gaps.append((cursor, w.a))
        cursor = w.e
    if T - cursor > 1e-9:
        gaps.append((cursor, T))
    return gaps


def run() -> dict:
    div_base = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))
    n_nodes = config.EXP2_N_CHEBYSHEV_RUN

    sol_base = solve_boundary(
        config.EXP2_K, config.EXP2_R, config.EXP2_NU, config.EXP2_T, div_base,
        n_nodes=n_nodes, tol=config.EXP2_FIXED_POINT_TOL, maxiter=config.EXP2_FIXED_POINT_MAXITER,
    )
    P_base = price(sol_base, 0.0, config.EXP2_BASE_S0)
    euro_base = european_put(sol_base, 0.0, config.EXP2_BASE_S0)
    dead_zones = _dead_zones(config.EXP2_K, config.EXP2_R, config.EXP2_T, div_base)

    # Convergence: double the node count and compare the base-case price.
    sol_base_2x = solve_boundary(
        config.EXP2_K, config.EXP2_R, config.EXP2_NU, config.EXP2_T, div_base,
        n_nodes=2 * n_nodes, tol=config.EXP2_FIXED_POINT_TOL, maxiter=config.EXP2_FIXED_POINT_MAXITER,
    )
    P_base_2x = price(sol_base_2x, 0.0, config.EXP2_BASE_S0)

    # Independent PDE cross-check (Section 11: "Crank-Nicolson ... agree to 3e-6").
    P_pde = pde_reference_price(
        config.EXP2_K, config.EXP2_R, config.EXP2_NU, config.EXP2_T, div_base,
        config.EXP2_BASE_S0, n_time=config.EXP2_PDE_N_TIME, n_space=config.EXP2_PDE_N_SPACE,
    )

    # Table 3/4 reference prices across the single-dividend cases.
    case_results = []
    for S0, D, r, label in config.EXP2_CASES:
        div = DividendSchedule(dates=np.array([0.5]), amounts=np.array([D])) if D > 0 else DividendSchedule(
            dates=np.array([]), amounts=np.array([])
        )
        sol = solve_boundary(
            config.EXP2_K, r, config.EXP2_NU, config.EXP2_T, div,
            n_nodes=n_nodes, tol=config.EXP2_FIXED_POINT_TOL, maxiter=config.EXP2_FIXED_POINT_MAXITER,
        )
        P = price(sol, 0.0, S0)
        paper_val = PAPER_REFERENCE_PRICE.get(label)
        case_results.append({
            "label": label, "S0": S0, "D": D, "r": r,
            "price": P, "paper_price": paper_val,
            "abs_diff": None if paper_val is None else abs(P - paper_val),
        })

    summary = {
        "base_case": {
            "K": config.EXP2_K, "S0": config.EXP2_BASE_S0, "nu": config.EXP2_NU,
            "r": config.EXP2_R, "T": config.EXP2_T, "dividend": {"date": 0.5, "amount": 2.0},
            "n_nodes_per_window": n_nodes,
            "price": P_base,
            "european_price": euro_base,
            "paper_price": PAPER_REFERENCE_PRICE["base"],
            "paper_european_price": PAPER_EUROPEAN_BASE,
            "abs_diff_price_vs_paper": abs(P_base - PAPER_REFERENCE_PRICE["base"]),
            "abs_diff_european_vs_paper": abs(euro_base - PAPER_EUROPEAN_BASE),
            "dead_zones": dead_zones,
            "paper_dead_zone": PAPER_DEAD_ZONE,
            "n_iter": sol_base.n_iter,
            "residual": sol_base.residual,
        },
        "convergence_check": {
            "n_nodes": n_nodes, "price": P_base,
            "n_nodes_2x": 2 * n_nodes, "price_2x": P_base_2x,
            "abs_diff": abs(P_base_2x - P_base),
        },
        "pde_cross_check": {
            "n_time": config.EXP2_PDE_N_TIME, "n_space": config.EXP2_PDE_N_SPACE,
            "price": P_pde, "abs_diff_vs_integral_equation": abs(P_pde - P_base),
            "paper_pde_agreement": "3e-6 at the paper's finest resolution (Section 11)",
        },
        "cases": case_results,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "exp2_reference_price.json"), "w") as f:
        json.dump(summary, f, indent=2)

    t_grid = np.linspace(1e-6, config.EXP2_T - 1e-6, 400)
    b_grid = np.asarray(sol_base.boundary(t_grid))
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(t_grid, b_grid, label="exercise boundary $b(t)$")
    for lo, hi in dead_zones:
        ax.axvspan(lo, hi, color="gray", alpha=0.3)
    ax.set_xlabel("time $t$")
    ax.set_ylabel("discounted gains level")
    ax.set_title("Exercise boundary, base case (shaded = dead zone)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp2_boundary.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
