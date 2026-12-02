"""Experiment 1 -- Perpetual American Put in the Bachelier Model (paper Section 4).

Computes the closed-form perpetual American put price and exercise boundary
(Theorem 5), checks the r -> 0 limit, and verifies the price against an
independent finite-maturity Crank-Nicolson PDE solve at T = 60 years.
Run with: python -m exp.exp1
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.perpetual import perpetual_put, perpetual_put_curve, pde_price_dividend_free

RESULTS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results")


def run() -> dict:
    result = perpetual_put(config.EXP1_K, config.EXP1_R, config.EXP1_NU, config.EXP1_S0)
    pde_price = pde_price_dividend_free(
        config.EXP1_K, config.EXP1_R, config.EXP1_NU, config.EXP1_PDE_T, config.EXP1_S0,
        n_time=config.EXP1_PDE_N_TIME, n_space=config.EXP1_PDE_N_SPACE,
        s_min=config.EXP1_PDE_S_MIN, s_max=config.EXP1_PDE_S_MAX,
    )

    # r -> 0 limit: sigma_inf -> infinity, b_inf -> -infinity (Section 4).
    small_r = [0.05, 0.01, 1e-3, 1e-4]
    limit_check = []
    for r in small_r:
        res = perpetual_put(config.EXP1_K, r, config.EXP1_NU, config.EXP1_S0)
        limit_check.append({"r": r, "sigma_inf": res.sigma_inf, "b_inf": res.b_inf})

    # Smooth-fit (C1) check at b_inf: compare left/right numerical derivatives.
    eps = 1e-4
    b_inf = result.b_inf
    left = perpetual_put_curve(config.EXP1_K, config.EXP1_R, config.EXP1_NU, np.array([b_inf - eps]))[0]
    right = perpetual_put_curve(config.EXP1_K, config.EXP1_R, config.EXP1_NU, np.array([b_inf + eps]))[0]
    at = perpetual_put_curve(config.EXP1_K, config.EXP1_R, config.EXP1_NU, np.array([b_inf]))[0]
    slope_left = (at - left) / eps
    slope_right = (right - at) / eps

    summary = {
        "K": config.EXP1_K,
        "nu": config.EXP1_NU,
        "r": config.EXP1_R,
        "S0": config.EXP1_S0,
        "sigma_inf": result.sigma_inf,
        "z_star": result.z_star,
        "b_inf": result.b_inf,
        "P_inf_closed_form": result.price_at_S,
        "P_pde_T60": pde_price,
        "paper_P_inf": 10.79024,
        "paper_P_pde_T60": 10.79038,
        "abs_diff_closed_form_vs_paper": abs(result.price_at_S - 10.79024),
        "abs_diff_pde_vs_paper": abs(pde_price - 10.79038),
        "smooth_fit_slope_left": slope_left,
        "smooth_fit_slope_right": slope_right,
        "smooth_fit_gap": abs(slope_right - slope_left),
        "r_to_zero_limit": limit_check,
    }

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "exp1_perpetual_put.json"), "w") as f:
        json.dump(summary, f, indent=2)

    S_grid = np.linspace(0.0, 200.0, 400)
    price_curve = perpetual_put_curve(config.EXP1_K, config.EXP1_R, config.EXP1_NU, S_grid)
    payoff = np.maximum(config.EXP1_K - S_grid, 0.0)
    fig, ax = plt.subplots(figsize=(6, 4.5))
    ax.plot(S_grid, price_curve, label="$P_\\infty(S)$ (Theorem 5)")
    ax.plot(S_grid, payoff, "--", color="gray", label="payoff $(K-S)^+$")
    ax.axvline(result.b_inf, color="red", linestyle=":", label=f"$b_\\infty$={result.b_inf:.3f}")
    ax.set_xlabel("Spot $S$")
    ax.set_ylabel("Price")
    ax.set_title("Perpetual American put in the Bachelier model")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "exp1_perpetual_put.png"), dpi=150)
    plt.close(fig)

    print(json.dumps(summary, indent=2))
    return summary


if __name__ == "__main__":
    run()
