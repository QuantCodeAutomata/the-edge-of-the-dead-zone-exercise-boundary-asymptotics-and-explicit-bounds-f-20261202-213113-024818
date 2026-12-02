"""Experiment 1: the perpetual American put in closed form (paper Section 4,
Theorem 5), verified against an independent finite-maturity PDE solve.

Custom implementation (paper Eq. 9 and Theorem 5): no library implements this
model-specific closed form, so it is coded directly from the equation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from src.bachelier import inverse_mills_ratio, normal_loss, sigma_infty


@dataclass
class PerpetualResult:
    sigma_inf: float
    z_star: float
    b_inf: float
    price_at_S: float


def perpetual_put(K: float, r: float, nu: float, S: float) -> PerpetualResult:
    """Closed-form perpetual American put (Theorem 5, Eq. 9):

    sigma_inf = nu / sqrt(2r);  lambda(z*) = K / sigma_inf;  b_inf = sigma_inf * z*
    P_inf(S) = K - S                               for S <= b_inf
             = (sigma_inf / Phi(-z*)) * ell(S/sigma_inf)   for S > b_inf
    """
    sig = sigma_infty(r, nu)
    target = K / sig

    # lambda(z) = phi(z)/Phi(-z) is strictly increasing from 0 to +inf (Section 4).
    lo, hi = -10.0, 10.0
    while inverse_mills_ratio(lo) > target:
        lo -= 10.0
    while inverse_mills_ratio(hi) < target:
        hi += 10.0
    z_star = brentq(lambda z: inverse_mills_ratio(z) - target, lo, hi, xtol=1e-13, rtol=1e-15)
    b_inf = sig * z_star

    if S <= b_inf:
        price = K - S
    else:
        price = (sig / norm.cdf(-z_star)) * normal_loss(S / sig)
    return PerpetualResult(sigma_inf=sig, z_star=z_star, b_inf=b_inf, price_at_S=float(price))


def perpetual_put_curve(K: float, r: float, nu: float, S: np.ndarray) -> np.ndarray:
    """Vectorised perpetual put price over a grid of spot values, same formula
    as perpetual_put but evaluated at every S (used for plotting and for the
    PDE terminal/payoff comparison)."""
    sig = sigma_infty(r, nu)
    target = K / sig
    lo, hi = -10.0, 10.0
    while inverse_mills_ratio(lo) > target:
        lo -= 10.0
    while inverse_mills_ratio(hi) < target:
        hi += 10.0
    z_star = brentq(lambda z: inverse_mills_ratio(z) - target, lo, hi, xtol=1e-13, rtol=1e-15)
    b_inf = sig * z_star
    S = np.asarray(S, dtype=float)
    price = np.where(
        S <= b_inf,
        K - S,
        (sig / norm.cdf(-z_star)) * normal_loss(S / sig),
    )
    return price


def pde_price_dividend_free(
    K: float, r: float, nu: float, T: float, S: float,
    *, n_time: int, n_space: int, s_min: float, s_max: float,
) -> float:
    """Independent Crank-Nicolson finite-difference solve of the dividend-free
    American put PDE

        dP/dt + (1/2) nu^2 d^2P/dS^2 + r S dP/dS - r P = 0,  P(T,S) = (K-S)^+,

    with the early-exercise obstacle (K-S)^+, used only to cross-check the
    closed-form perpetual price (Theorem 5) at a long finite maturity T, as
    the paper does ("An independent PDE solve at T = 60 years").

    Custom implementation: a direct Crank-Nicolson / projected-SOR solver for
    the free-boundary PDE; grid size and bounds are not specified by the paper.
    """
    ds = (s_max - s_min) / n_space
    dt = T / n_time
    S_grid = s_min + ds * np.arange(n_space + 1)
    payoff = np.maximum(K - S_grid, 0.0)
    P = payoff.copy()

    # Interior tridiagonal coefficients for the operator L = r*S*d/dS + 1/2 nu^2 d2/dS2 - r
    i = np.arange(1, n_space)
    Si = S_grid[i]
    a = 0.5 * nu ** 2 / ds ** 2 - 0.5 * r * Si / ds
    b = -nu ** 2 / ds ** 2 - r
    c = 0.5 * nu ** 2 / ds ** 2 + 0.5 * r * Si / ds

    from scipy.linalg import solve_banded

    ab = np.zeros((3, n_space - 1))
    n_rannacher = min(4, n_time)  # Rannacher start: fully-implicit steps to damp the payoff kink
    for step in range(n_time):
        theta = 1.0 if step < n_rannacher else 0.5  # Crank-Nicolson after the Rannacher start
        lower_A = -theta * dt * a
        diag_A = 1.0 - theta * dt * b
        upper_A = -theta * dt * c
        lower_B = (1 - theta) * dt * a
        diag_B = 1.0 + (1 - theta) * dt * b
        upper_B = (1 - theta) * dt * c
        rhs = lower_B * P[i - 1] + diag_B * P[i] + upper_B * P[i + 1]
        # boundary contributions (Dirichlet: P = payoff at the grid edges)
        rhs[0] += theta * dt * a[0] * payoff[0]
        rhs[-1] += theta * dt * c[-1] * payoff[-1]
        ab[0, 1:] = upper_A[:-1]
        ab[1, :] = diag_A
        ab[2, :-1] = lower_A[1:]
        interior = solve_banded((1, 1), ab, rhs)
        P_new = payoff.copy()
        P_new[i] = interior
        # American obstacle: project onto the payoff.
        P_new = np.maximum(P_new, payoff)
        P = P_new

    return float(np.interp(S, S_grid, P))
