"""Experiment 3 -- Exercise Boundary Asymptotics at the Edge of a Dead Zone
(paper Section 9, Theorems 14 and 19, Proposition 17).

For each single-dividend case, computes four quantities as the time left in
the pre-dividend exercise window, tau = t1 - t, shrinks toward zero:
  - c_d(t): the single-date upper bound (Theorem 14);
  - q(t) and q(t) - 2*eta: the single-Gaussian sandwich (Proposition 17);
  - the exact asymptotic boundary B_* - Sigma*z (Theorem 19);
  - a numerical exercise boundary from backward induction near t1.
Verifies the sandwich q(t) - 2*eta <= b(t) <= q(t) and that the gap between
the numerical boundary and the asymptotic formula shrinks as tau decreases.

Run with: python -m exp.exp3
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
from src.edge_asymptotics import (
    asymptotic_boundary,
    dead_zone_edge,
    numerical_boundary_near_edge,
    sandwich_q,
    single_date_bound,
    time_value_g,
)
from src.integral_equation import solve_boundary

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Paper Section 9, Table 2 (page 12-14): c_d, q, numerical boundary, asymptotic
# boundary, and the gap (numerical - asymptotic), by tau, for each case.
PAPER_TABLE2 = {
    "D=2": {
        1e-2: {"c_d": 70.94, "q": 63.04, "numerical": 62.44, "q_minus_2eta": 53.16, "asymptotic": 59.53, "gap": 2.91},
        1e-6: {"c_d": 42.31, "q": 31.75, "numerical": 31.70, "q_minus_2eta": 30.76, "asymptotic": 31.15, "gap": 0.56},
    },
    "D=0.5": {
        1e-2: {"c_d": 84.78, "q": 74.47, "numerical": 73.71, "asymptotic": 71.84, "gap": 1.87},
        1e-6: {"c_d": 70.40, "q": 57.48, "numerical": 57.45, "asymptotic": 57.06, "gap": 0.39},
    },
}
# Section 9.1: geometry (t1, Delta, Sigma, B_*) of the D=2 and D=0.5 cases.
PAPER_GEOMETRY = {
    "D=2": {"t1": 0.1039, "Delta": 0.396, "Sigma": 12.398, "B_star": 82.098},
    "D=0.5": {"t1": 0.4002, "Delta": 0.100, "Sigma": 6.176, "B_star": 80.635},
}


def run() -> dict:
    n_nodes = config.EXP2_N_CHEBYSHEV_RUN
    n_time = config.EXP3_BACKWARD_DT_STEPS_RUN
    n_y = config.EXP3_BACKWARD_Y_LEVELS_RUN
    taus = config.EXP3_TAUS

    case_results = []
    fig, axes = plt.subplots(1, len(config.EXP3_CASES), figsize=(5 * len(config.EXP3_CASES), 4.5), squeeze=False)
    for idx, (r, D, d, label) in enumerate(config.EXP3_CASES):
        div = DividendSchedule(dates=np.array([d]), amounts=np.array([D]))
        sol = solve_boundary(config.EXP3_K, r, config.EXP3_NU, config.EXP3_T, div,
                              n_nodes=n_nodes, n_gauss=32, maxiter=config.EXP2_FIXED_POINT_MAXITER,
                              tol=config.EXP2_FIXED_POINT_TOL)
        edge = dead_zone_edge(config.EXP3_K, r, config.EXP3_NU, config.EXP3_T, div)
        B_star = float(sol.boundary(np.array([edge.d]))[0])
        g = lambda w: time_value_g(sol, edge.d, edge.k_d, w)
        # The backward-induction window [t1 - window_length, t1] must stay at
        # or after time 0; shrink it for cases where t1 itself is small (here,
        # the low-rate, large-dividend case where the pre-dividend window is
        # almost the whole dead zone).
        window_length = min(config.EXP3_WINDOW_LENGTH, 0.9 * edge.t1)
        boundary_fn = numerical_boundary_near_edge(
            config.EXP3_K, r, config.EXP3_NU, edge, sol,
            window_length=window_length, n_time=n_time, n_y=n_y,
        )

        rows = []
        # Skip tau values for which t1 - tau would fall before time 0: the
        # r=2%, D=1 case has a pre-dividend window starting almost at t=0
        # (t1 is tiny), so the largest tau values have no valid query point.
        feasible_taus = [tau for tau in taus if tau < edge.t1]
        for tau in feasible_taus:
            t = edge.t1 - tau
            cd = float(single_date_bound(t, config.EXP3_K, r, config.EXP3_NU, edge))
            q, q_minus_2eta, eta = sandwich_q(t, config.EXP3_K, r, config.EXP3_NU, edge, g)
            asym = asymptotic_boundary(tau, r, edge, B_star)
            numerical = float(boundary_fn(np.array([t]))[0])
            paper_row = PAPER_TABLE2.get(label, {}).get(tau, {})
            rows.append({
                "tau": tau, "t": t, "c_d": cd, "q": q, "q_minus_2eta": q_minus_2eta, "eta": eta,
                "asymptotic_boundary": asym["boundary_exact_z"], "numerical_boundary": numerical,
                "gap_numerical_minus_asymptotic": numerical - asym["boundary_exact_z"],
                "sandwich_holds": bool(q_minus_2eta - 1e-6 <= numerical <= q + 1e-6),
                "paper_c_d": paper_row.get("c_d"), "paper_q": paper_row.get("q"),
                "paper_numerical": paper_row.get("numerical"), "paper_gap": paper_row.get("gap"),
            })

        paper_geom = PAPER_GEOMETRY.get(label, {})
        case_results.append({
            "label": label, "r": r, "D": D, "d": d,
            "t1": edge.t1, "Delta": edge.Delta, "Sigma": edge.Sigma, "B_star": B_star,
            "paper_t1": paper_geom.get("t1"), "paper_Delta": paper_geom.get("Delta"),
            "paper_Sigma": paper_geom.get("Sigma"), "paper_B_star": paper_geom.get("B_star"),
            "rows": rows,
        })

        ax = axes[0][idx]
        taus_arr = np.array(feasible_taus)
        ax.plot(taus_arr, [row["c_d"] for row in rows], "o-", label="$c_d(t)$ (Thm 14)")
        ax.plot(taus_arr, [row["q"] for row in rows], "s-", label="$q(t)$ (Prop 17)")
        ax.plot(taus_arr, [row["numerical_boundary"] for row in rows], "k.-", label="numerical $b(t)$")
        ax.plot(taus_arr, [row["asymptotic_boundary"] for row in rows], "x--", label="$B_*-\\Sigma z$ (Thm 19)")
        ax.set_xscale("log")
        ax.invert_xaxis()
        ax.set_xlabel(r"$\tau = t_1 - t$")
        ax.set_ylabel("boundary level")
        ax.set_title(f"Edge of dead zone, {label}")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp3_edge_asymptotics.png"), dpi=150)
    plt.close(fig)

    summary = {
        "cases": case_results,
        "config": {"n_nodes_boundary": n_nodes, "backward_time_steps": n_time, "backward_y_levels": n_y,
                   "backward_time_steps_paper": config.EXP3_BACKWARD_DT_STEPS_PAPER,
                   "backward_y_levels_paper": config.EXP3_BACKWARD_Y_LEVELS_PAPER},
    }
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "exp3_edge_asymptotics.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
