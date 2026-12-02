"""Experiment 4 -- Explicit Price Bounds for American Puts with a Single Cash
Dividend Using Line Rules (paper Sections 6-8, Theorems 9, 11, 12; Corollary 8;
numerical evidence Section 11, Tables 3-4).

For each single-dividend case of Table 4, optimises one straight-line exercise
rule per window (Theorem 11/13) to get a lower bound L^L, certifies its
continuation (Theorem 12) to get an upper bound U^L, and checks that the
Volterra-integral-equation reference price (same cases as experiment 2) lies
inside [L^L, U^L]. Also computes the single-date upper bound U_1 (Theorem
9(b)) and the pre-dividend premium bound (Corollary 8) for the base case
(Table 3).
Run with: python -m exp.exp4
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
from src.integral_equation import price, solve_boundary
from src.price_bounds import (
    certified_upper_bound,
    optimize_line_rules,
    pre_dividend_premium_bound,
    single_date_upper_bound,
)

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Paper Table 4 (Section 11): lower bound L^L, reference price, upper bound U^L.
PAPER_TABLE4 = {
    "S0=80": {"L": 20.61067, "ref": 20.61312, "U": 20.61722},
    "S0=90": {"L": 12.75093, "ref": 12.75462, "U": 12.75848},
    "D=0": {"L": 6.03625, "ref": 6.04317, "U": 6.04645},
    "base": {"L": 6.86806, "ref": 6.87210, "U": 6.87474},
    "D=0.1": {"L": 6.07014, "ref": 6.07377, "U": 6.07692},
    "S0=110": {"L": 3.15102, "ref": 3.15406, "U": 3.15536},
    "D=6": {"L": 8.90176, "ref": 8.90584, "U": 8.90903},
    "r=1%": {"L": 8.51845, "ref": 8.52053, "U": 8.52125},
}
PAPER_U1_BASE = 7.07759  # Table 3, base case single-date upper bound
PAPER_PI_PRE_BASE = 1.4e-10  # Table 3, base case pre-dividend premium


def _div_schedule(D: float) -> DividendSchedule:
    if D <= 0:
        return DividendSchedule(dates=np.array([]), amounts=np.array([]))
    return DividendSchedule(dates=np.array([config.EXP4_D_DATE]), amounts=np.array([D]))


def run() -> dict:
    n_gauss = config.EXP4_QUAD_NODES_RUN
    n_grid = config.EXP4_CERT_GRID_RUN
    case_results = []
    for S0, D, r, label in config.EXP4_CASES:
        div = _div_schedule(D)
        ref_sol = solve_boundary(config.EXP4_K, r, config.EXP4_NU, config.EXP4_T, div,
                                  n_nodes=config.EXP2_N_CHEBYSHEV_RUN, maxiter=config.EXP2_FIXED_POINT_MAXITER,
                                  tol=config.EXP2_FIXED_POINT_TOL)
        ref_price = price(ref_sol, 0.0, S0)

        lb_sol = optimize_line_rules(config.EXP4_K, r, config.EXP4_NU, config.EXP4_T, div, S0,
                                      n_gauss=n_gauss, n_hermite=16, max_std=config.EXP4_LINE_MAX_STD)
        upper, _ = certified_upper_bound(lb_sol, S0, threshold=config.EXP4_CERT_THRESHOLD,
                                          n_grid=n_grid, bisection_tol=config.EXP4_BISECTION_TOL,
                                          n_gauss_challenger=max(16, n_gauss // 4))

        paper = PAPER_TABLE4.get(label, {})
        case_results.append({
            "label": label, "S0": S0, "D": D, "r": r,
            "lower_bound": lb_sol.lower_bound,
            "reference_price": ref_price,
            "upper_bound": upper,
            "width_cents": 100.0 * (upper - lb_sol.lower_bound),
            "brackets_reference": bool(lb_sol.lower_bound <= ref_price <= upper),
            "paper_L": paper.get("L"), "paper_ref": paper.get("ref"), "paper_U": paper.get("U"),
            "abs_diff_L_vs_paper": None if "L" not in paper else abs(lb_sol.lower_bound - paper["L"]),
            "abs_diff_U_vs_paper": None if "U" not in paper else abs(upper - paper["U"]),
        })

    # Table 3: single-date upper bound U_1 and pre-dividend premium bound,
    # base case (S0=100, D=2 at d=0.5, r=5%).
    div_base = _div_schedule(2.0)
    windows = exercise_windows(config.EXP4_K, 0.05, config.EXP4_T, div_base)
    t1 = windows[0].e if len(windows) > 1 else 0.0
    U1, _ = single_date_upper_bound(config.EXP4_K, 0.05, config.EXP4_NU, config.EXP4_T, div_base, 100.0,
                                     n_gauss=96, n_candidates=80)
    pi_pre = pre_dividend_premium_bound(config.EXP4_K, 0.05, config.EXP4_NU, config.EXP4_T, t1, div_base, 100.0,
                                         n_gauss=96, n_candidates=80)

    base_case_lb = next(c for c in case_results if c["label"] == "base")

    summary = {
        "table4_cases": case_results,
        "table3_base_case": {
            "t1": t1,
            "U1_single_date_upper_bound": U1,
            "paper_U1": PAPER_U1_BASE,
            "abs_diff_U1_vs_paper": abs(U1 - PAPER_U1_BASE),
            "pi_pre_dividend_premium_bound": pi_pre,
            "paper_pi_pre": PAPER_PI_PRE_BASE,
        },
        "config": {"n_gauss_quadrature": n_gauss, "n_certification_grid": n_grid,
                   "n_gauss_paper_finest": config.EXP4_QUAD_NODES_PAPER,
                   "n_grid_paper_finest": config.EXP4_CERT_GRID_PAPER},
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "exp4_price_bounds.json"), "w") as f:
        json.dump(summary, f, indent=2)

    labels = [c["label"] for c in case_results]
    lowers = [c["lower_bound"] for c in case_results]
    refs = [c["reference_price"] for c in case_results]
    uppers = [c["upper_bound"] for c in case_results]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.fill_between(x, lowers, uppers, color="steelblue", alpha=0.3, step="mid", label="$[L^L, U^L]$ bracket")
    ax.plot(x, refs, "ko", label="reference price")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Price")
    ax.set_title("Explicit price bounds, single dividend (Table 4)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp4_brackets.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
