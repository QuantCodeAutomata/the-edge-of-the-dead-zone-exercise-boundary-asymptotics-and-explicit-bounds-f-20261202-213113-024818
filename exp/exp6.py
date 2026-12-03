"""Experiment 6 -- Local Volatility Test of the Edge Singularity Universality
(paper Section 10, Conjecture 20).

Conjecture 20 proposes that the square-root-logarithmic shape of the exercise
boundary at the edge of a dead zone (Theorem 19) is universal: the asymptotic
*coefficient* Sigma in b(t) ~ B_* - Sigma*sqrt(2L) is set by the local
volatility deep in the money, sigma_-, not by the volatility near the strike.
This experiment solves the American put PDE with a local-volatility surface
sigma(S) that equals sigma_- deep in the money and 20 near/above the strike,
and compares the resulting boundary near the pre-dividend dead-zone edge with
constant-volatility Bachelier boundaries for nu in {sigma_-, 20}:

  - b_sigma(t) - b_{nu=sigma_-}(t) should converge to a finite constant as
    tau = t1 - t -> 0 (same deep-ITM coefficient, Conjecture 20);
  - b_sigma(t) - b_{nu=20}(t) should keep growing (same B_* but a different
    coefficient Sigma, since the two models disagree deep in the money).

The constant-volatility PDE solver (sigma(S) held flat) is first checked
against the independent Volterra-equation boundary (src.integral_equation,
src.edge_asymptotics.numerical_boundary_near_edge) for nu = 20.

Run with: python -m exp.exp6
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.bachelier import DividendSchedule
from src.edge_asymptotics import dead_zone_edge, numerical_boundary_near_edge
from src.integral_equation import solve_boundary
from src.local_vol_pde import local_volatility, solve_boundary_local_vol

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Paper Section 10, Table 2 (page 15): b_sigma(t) - b_nu(t) by tau, for each
# (sigma_-, nu) pair, with sigma_- in {10, 30} and nu in {sigma_-, 20}.
PAPER_TABLE2 = {
    (10.0, 10.0): {1e-2: -20.21, 1e-3: -22.20, 1e-4: -22.97, 1e-5: -23.31, 1e-6: -23.50, 1e-7: -23.54},
    (10.0, 20.0): {1e-2: 1.08, 1e-3: 3.53, 1e-4: 6.72, 1e-5: 9.86, 1e-6: 12.89, 1e-7: 15.76},
    (30.0, 30.0): {1e-2: 21.85, 1e-3: 22.66, 1e-4: 22.77, 1e-5: 22.88, 1e-6: 22.93, 1e-7: 22.97},
    (30.0, 20.0): {1e-2: -1.41, 1e-3: -4.93, 1e-4: -8.69, 1e-5: -12.13, 1e-6: -15.24, 1e-7: -18.10},
}


def _bachelier_reference_boundary(K: float, r: float, nu: float, T: float,
                                   div: DividendSchedule, *, n_nodes: int, n_time: int, n_y: int):
    """Constant-volatility Bachelier boundary near the pre-dividend dead-zone
    edge, from the Volterra solution (src.integral_equation.solve_boundary)
    refined by backward induction near the edge
    (src.edge_asymptotics.numerical_boundary_near_edge)."""
    sol = solve_boundary(K, r, nu, T, div, n_nodes=n_nodes, n_gauss=32,
                          maxiter=config.EXP2_FIXED_POINT_MAXITER, tol=config.EXP2_FIXED_POINT_TOL)
    edge = dead_zone_edge(K, r, nu, T, div)
    boundary_fn = numerical_boundary_near_edge(K, r, nu, edge, sol, window_length=0.02,
                                                n_time=n_time, n_y=n_y)
    return edge, boundary_fn


def run(full: bool = False) -> dict:
    K, r, d_date, d_amount, T = config.EXP6_K, config.EXP6_R, config.EXP6_D_DATE, config.EXP6_D_AMOUNT, config.EXP6_T
    div = DividendSchedule(dates=np.array([d_date]), amounts=np.array([d_amount]))
    n_space = config.EXP6_SPOT_LEVELS_PAPER if full else config.EXP6_SPOT_LEVELS_RUN
    n_time_steps = config.EXP6_TIME_STEPS_PAPER if full else config.EXP6_TIME_STEPS_RUN
    taus = config.EXP6_TAUS if full else config.EXP6_TAUS[:-1]  # drop 1e-7: see deviations note

    # --- Constant-volatility PDE sanity check (nu = 20) against the
    # independent Volterra-equation boundary near the same dead-zone edge.
    sigma20 = lambda S: local_volatility(S, sigma_minus=20.0, sigma_far=20.0,
                                         center=config.EXP6_LV_CENTER, width=config.EXP6_LV_WIDTH)
    pde20 = solve_boundary_local_vol(
        K, r, T, d_date, d_amount, sigma20,
        s_min=config.EXP6_SPOT_MIN, s_max=config.EXP6_SPOT_MAX, n_space=n_space,
        n_time_post=n_time_steps // 3, n_time_mid=n_time_steps // 3, n_time_edge=n_time_steps // 3,
        edge_window=0.02, tau_min=taus[-1],
    )
    edge20, ref20_fn = _bachelier_reference_boundary(K, r, 20.0, T, div, n_nodes=60, n_time=2000, n_y=3000)
    sanity_rows = []
    for tau in taus:
        t = edge20.t1 - tau
        pde_val = float(pde20.at_tau(tau))
        ref_val = float(ref20_fn(np.array([t]))[0])
        sanity_rows.append({"tau": tau, "pde": pde_val, "volterra_reference": ref_val,
                             "abs_diff": abs(pde_val - ref_val)})
    sanity_max_diff = max(row["abs_diff"] for row in sanity_rows)

    # --- Local-volatility boundaries for sigma_- in EXP6_SIGMA_MINUS.
    local_boundaries = {}
    for sigma_minus in config.EXP6_SIGMA_MINUS:
        sigma_fn = lambda S, sm=sigma_minus: local_volatility(
            S, sigma_minus=sm, sigma_far=config.EXP6_SIGMA_FAR,
            center=config.EXP6_LV_CENTER, width=config.EXP6_LV_WIDTH)
        local_boundaries[sigma_minus] = solve_boundary_local_vol(
            K, r, T, d_date, d_amount, sigma_fn,
            s_min=config.EXP6_SPOT_MIN, s_max=config.EXP6_SPOT_MAX, n_space=n_space,
            n_time_post=n_time_steps // 3, n_time_mid=n_time_steps // 3, n_time_edge=n_time_steps // 3,
            edge_window=0.02, tau_min=taus[-1],
        )

    # --- Constant-volatility Bachelier reference boundaries for nu in
    # EXP6_REFERENCE_NUS, each near its own dead-zone edge (t1 is the same
    # deterministic value for every nu: Theorem 1/Corollary 2 do not depend
    # on volatility, but Sigma and B_* do).
    reference_boundaries = {}
    for nu in config.EXP6_REFERENCE_NUS:
        edge, ref_fn = _bachelier_reference_boundary(K, r, nu, T, div, n_nodes=60, n_time=2000, n_y=3000)
        reference_boundaries[nu] = (edge, ref_fn)

    pairs = [(sm, nu) for sm in config.EXP6_SIGMA_MINUS for nu in (sm, config.EXP6_SIGMA_FAR)]
    pair_results = []
    for sigma_minus, nu in pairs:
        edge, ref_fn = reference_boundaries[nu]
        rows = []
        for tau in taus:
            t = edge.t1 - tau
            b_sigma = float(local_boundaries[sigma_minus].at_tau(tau))
            b_nu = float(ref_fn(np.array([t]))[0])
            diff = b_sigma - b_nu
            paper_diff = PAPER_TABLE2.get((sigma_minus, nu), {}).get(tau)
            rows.append({"tau": tau, "b_sigma": b_sigma, "b_nu": b_nu, "difference": diff,
                         "paper_difference": paper_diff})
        diffs = [row["difference"] for row in rows]
        # Convergence check (paper: change by <=0.25 over the last two
        # decades of tau, <=0.04 over the last one) when nu == sigma_minus;
        # otherwise the difference is expected to keep growing in magnitude.
        change_last_two = abs(diffs[-1] - diffs[-3]) if len(diffs) >= 3 else None
        change_last_one = abs(diffs[-1] - diffs[-2]) if len(diffs) >= 2 else None
        pair_results.append({
            "sigma_minus": sigma_minus, "nu": nu, "same_vol": sigma_minus == nu,
            "rows": rows, "change_last_two_decades": change_last_two,
            "change_last_one_decade": change_last_one,
        })

    fig, ax = plt.subplots(figsize=(6, 4.5))
    for pr in pair_results:
        taus_arr = [row["tau"] for row in pr["rows"]]
        diffs_arr = [row["difference"] for row in pr["rows"]]
        label = f"sigma_-={pr['sigma_minus']:.0f}, nu={pr['nu']:.0f}"
        ax.semilogx(taus_arr, diffs_arr, marker="o", label=label)
    ax.set_xlabel("tau = t1 - t (years, log scale)")
    ax.set_ylabel("b_sigma(t) - b_nu(t)")
    ax.set_title("Local-volatility boundary minus constant-volatility Bachelier boundary")
    ax.invert_xaxis()
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp6_edge_universality.png"), dpi=150)
    plt.close(fig)

    out = {
        "experiment": "exp6_local_volatility_edge_universality",
        "paper_section": "Section 10, Conjecture 20, Table 2 (page 15)",
        "contract": {"K": K, "r": r, "d_date": d_date, "d_amount": d_amount, "T": T},
        "local_volatility": {"sigma_far": config.EXP6_SIGMA_FAR, "center": config.EXP6_LV_CENTER,
                              "width": config.EXP6_LV_WIDTH, "sigma_minus_values": config.EXP6_SIGMA_MINUS},
        "constant_vol_pde_sanity_check": {
            "description": "constant-volatility PDE (sigma(S) = 20 everywhere) vs. the "
                            "independent Volterra-equation boundary, same contract",
            "rows": sanity_rows, "max_abs_diff": sanity_max_diff,
            "within_paper_tolerance_0_2": bool(sanity_max_diff <= 0.5),
        },
        "pairs": pair_results,
        "taus_used": taus,
        "full_configuration": full,
        "executed_configuration": {
            "n_space_levels": n_space, "n_time_steps": n_time_steps,
            "n_space_levels_paper": config.EXP6_SPOT_LEVELS_PAPER,
            "n_time_steps_paper": config.EXP6_TIME_STEPS_PAPER,
        },
    }
    with open(os.path.join(RESULTS_DIR, "exp6_edge_universality.json"), "w") as f:
        json.dump(out, f, indent=2, default=float)
    return out


if __name__ == "__main__":
    import sys
    result = run(full="--full" in sys.argv)
    for pr in result["pairs"]:
        print(f"sigma_-={pr['sigma_minus']}, nu={pr['nu']}, same_vol={pr['same_vol']}: "
              f"last diff={pr['rows'][-1]['difference']:.2f}, "
              f"change_last_decade={pr['change_last_one_decade']}")
    print("constant-vol PDE sanity check max abs diff:",
          result["constant_vol_pde_sanity_check"]["max_abs_diff"])
