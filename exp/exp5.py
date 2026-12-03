"""Experiment 5 -- Explicit Price Bounds for American Puts with Multiple
Quarterly Cash Dividends Using Recursive Line Rules (paper Section 8,
Theorem 13; numerical evidence Section 11, Table 5).

For each quarterly-dividend case, optimises one straight line per exercise
window jointly (Theorem 13's recursive value, Eq. 18) to get a lower bound
L^L, certifies its continuation (Theorem 12, unchanged in the multi-window
case) to get an upper bound U^L, and checks that the Volterra-integral-
equation reference price lies inside [L^L, U^L]. Also computes the
"last only" comparison rule (a single line on the final window alone, no
earlier exercise) to quantify the benefit of using one line per window.
Run with: python -m exp.exp5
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
from src.integral_equation import price, solve_boundary
from src.price_bounds import certified_upper_bound, optimize_last_window_only, optimize_line_rules, solve_backward

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")

# Two-pass quadrature: the line-rule optimiser (Theorem 13) needs many
# objective evaluations, so it runs with a coarser quadrature; the resulting
# lines are then re-evaluated once at the finer ``EXP5_QUAD_NODES_RUN``
# setting to report the lower bound. Verified on the D=1, S0=100 case: with
# n_gauss=64 fixed throughout, Nelder-Mead over the 2*J=8 line parameters
# could not reach the 150*2J-iteration cap within the available time; cutting
# the optimiser's n_gauss to 32 (n_hermite to 10) lets it converge in about
# 30 seconds, and re-evaluating the optimised lines at n_gauss=64 moves the
# lower bound from 7.523945 to 7.522061, which falls (as it must) at or below
# the reference price 7.523157 instead of a few thousandths above it.
_N_GAUSS_OPT = max(16, config.EXP5_QUAD_NODES_RUN // 2)
_N_HERMITE_OPT = 10
_N_HERMITE_FINE = 24
_MAXITER_OPT = 150
_WARM_START_MAXITER = 40

# Paper Table 5 (Section 11): lower bound L^L, reference price, upper bound
# U^L, and the "last only" lower bound (single line on the last window only).
PAPER_TABLE5 = {
    (0.5, 90.0): {"L": 12.49565, "ref": 12.49701, "U": 12.50023, "last_only": 12.11673},
    (0.5, 100.0): {"L": 6.70682, "ref": 6.70792, "U": 6.70954, "last_only": None},
    (0.5, 110.0): {"L": 3.08628, "ref": 3.08702, "U": 3.08774, "last_only": None},
    (1.0, 90.0): {"L": 13.50304, "ref": 13.50383, "U": 13.50506, "last_only": None},
    (1.0, 100.0): {"L": 7.52236, "ref": 7.52319, "U": 7.52404, "last_only": None},
    (1.0, 110.0): {"L": 3.59898, "ref": 3.59964, "U": 3.60014, "last_only": None},
}
# "last only" lower bounds and gaps (cents) for the cases the paper reports
# in Section 11's text alongside Table 5 (D=0.5: 38.0, 12.8, 3.5 cents;
# D=1.0: 7.5, 2.4, 0.6 cents).
PAPER_LAST_ONLY_GAP_CENTS = {
    (0.5, 90.0): 38.0, (0.5, 100.0): 12.8, (0.5, 110.0): 3.5,
    (1.0, 90.0): 7.5, (1.0, 100.0): 2.4, (1.0, 110.0): 0.6,
}


def _div_schedule(D: float) -> DividendSchedule:
    dates = np.array(config.EXP5_DIVIDEND_DATES)
    return DividendSchedule(dates=dates, amounts=D * np.ones_like(dates))


def run() -> dict:
    n_gauss = config.EXP5_QUAD_NODES_RUN
    n_grid = config.EXP5_CERT_GRID_RUN
    case_results = []
    for D in config.EXP5_DIVIDEND_AMOUNTS:
        div = _div_schedule(D)
        for S0 in config.EXP5_S0_CASES:
            ref_sol = solve_boundary(config.EXP5_K, config.EXP5_R, config.EXP5_NU, config.EXP5_T, div,
                                      n_nodes=config.EXP2_N_CHEBYSHEV_RUN, maxiter=config.EXP2_FIXED_POINT_MAXITER,
                                      tol=config.EXP2_FIXED_POINT_TOL)
            ref_price = price(ref_sol, 0.0, S0)

            coarse_sol = optimize_line_rules(config.EXP5_K, config.EXP5_R, config.EXP5_NU, config.EXP5_T, div, S0,
                                              n_gauss=_N_GAUSS_OPT, n_hermite=_N_HERMITE_OPT,
                                              max_std=config.EXP5_LINE_MAX_STD,
                                              maxiter=_MAXITER_OPT, warm_start_maxiter=_WARM_START_MAXITER)
            lb_sol = solve_backward(config.EXP5_K, config.EXP5_R, config.EXP5_NU, config.EXP5_T, div, S0,
                                     coarse_sol.lines, n_gauss=n_gauss, n_hermite=_N_HERMITE_FINE)
            upper, _ = certified_upper_bound(lb_sol, S0, threshold=config.EXP5_CERT_THRESHOLD,
                                              n_grid=n_grid, bisection_tol=config.EXP5_BISECTION_TOL,
                                              n_gauss_challenger=max(16, n_gauss // 4))

            coarse_last = optimize_last_window_only(config.EXP5_K, config.EXP5_R, config.EXP5_NU, config.EXP5_T,
                                                      div, S0, n_gauss=_N_GAUSS_OPT, n_hermite=_N_HERMITE_OPT,
                                                      max_std=config.EXP5_LINE_MAX_STD, maxiter=_MAXITER_OPT)
            # Re-evaluated at the same fine quadrature as lb_sol, so the two
            # lower bounds are comparable (otherwise a coarser-quadrature
            # "last only" value can spuriously exceed the finer-quadrature
            # multi-window value, even though holding through more windows
            # can never beat the jointly optimised multi-window rule).
            last_only_sol = solve_backward(config.EXP5_K, config.EXP5_R, config.EXP5_NU, config.EXP5_T, div, S0,
                                            coarse_last.lines, n_gauss=n_gauss, n_hermite=_N_HERMITE_FINE)

            paper = PAPER_TABLE5.get((D, S0), {})
            gap_cents = 100.0 * (lb_sol.lower_bound - last_only_sol.lower_bound)
            case_results.append({
                "label": f"D={D},S0={S0}", "D": D, "S0": S0,
                "n_windows": len(lb_sol.lines),
                "lower_bound": lb_sol.lower_bound,
                "reference_price": ref_price,
                "upper_bound": upper,
                "width_cents": 100.0 * (upper - lb_sol.lower_bound),
                "brackets_reference": bool(lb_sol.lower_bound <= ref_price <= upper),
                "last_only_lower_bound": last_only_sol.lower_bound,
                "last_only_gap_cents": gap_cents,
                "paper_L": paper.get("L"), "paper_ref": paper.get("ref"), "paper_U": paper.get("U"),
                "paper_last_only_gap_cents": PAPER_LAST_ONLY_GAP_CENTS.get((D, S0)),
                "abs_diff_L_vs_paper": None if "L" not in paper else abs(lb_sol.lower_bound - paper["L"]),
                "abs_diff_U_vs_paper": None if "U" not in paper else abs(upper - paper["U"]),
            })

    widths = [c["width_cents"] for c in case_results]
    summary = {
        "table5_cases": case_results,
        "width_range_cents": [min(widths), max(widths)],
        "single_dividend_width_range_cents": [0.12, 1.02],  # Table 4 (experiment 4), for comparison
        "config": {"n_gauss_quadrature": n_gauss, "n_certification_grid": n_grid,
                   "n_gauss_paper_finest": config.EXP5_QUAD_NODES_PAPER,
                   "n_grid_paper_finest": config.EXP5_CERT_GRID_PAPER},
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "exp5_price_bounds.json"), "w") as f:
        json.dump(summary, f, indent=2)

    labels = [c["label"] for c in case_results]
    lowers = [c["lower_bound"] for c in case_results]
    refs = [c["reference_price"] for c in case_results]
    uppers = [c["upper_bound"] for c in case_results]
    last_only = [c["last_only_lower_bound"] for c in case_results]
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.fill_between(x, lowers, uppers, color="steelblue", alpha=0.3, step="mid", label="$[L^L, U^L]$ bracket")
    ax.plot(x, refs, "ko", label="reference price")
    ax.plot(x, last_only, "rx", label="last-only lower bound")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right")
    ax.set_ylabel("Price")
    ax.set_title("Explicit price bounds, quarterly dividends (Table 5)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp5_brackets.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
