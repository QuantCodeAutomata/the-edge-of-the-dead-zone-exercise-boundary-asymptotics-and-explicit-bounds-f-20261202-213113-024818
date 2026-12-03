"""Finite-difference American put under local volatility, with one cash
dividend (paper Section 10, Conjecture 20: universality of the edge
singularity).

Custom implementation (paper Section 10 implementation notes): Crank-Nicolson
time stepping in spot space (not the variance-time change of variable used
elsewhere in this repository, since the diffusion coefficient sigma(S)^2 now
depends on the spot level), with Rannacher start (two fully-implicit steps
after every non-smooth point: expiry and the ex-dividend date) and a
Brennan-Schwartz projection onto the American obstacle (K - S)_+ at every
time step. The dividend is applied as a shift of the grid: the continuation
value just before the ex-date at spot S equals the value just after the
ex-date at spot S - D (Section 10: "the dividend applied as a shift of the
grid at the ex-date").

No library implements this local-volatility American-put solver with the
paper's exact discretisation; it is coded directly from the PDE
d P/dt + 1/2 sigma(S)^2 d^2P/dS^2 + rS dP/dS - rP = 0 given in Section 10.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.integral_equation import _brennan_schwartz


def local_volatility(
    S: np.ndarray | float, sigma_minus: float, sigma_far: float = 20.0,
    center: float = 60.0, width: float = 8.0,
) -> np.ndarray | float:
    """sigma(S) = sigma_minus + (sigma_far - sigma_minus)/2 * (1 + tanh((S-center)/width))
    (paper Section 10): approximately sigma_minus deep in the money and
    sigma_far near/above the strike, joined smoothly at S = center."""
    S = np.asarray(S, dtype=float)
    return sigma_minus + (sigma_far - sigma_minus) * 0.5 * (1.0 + np.tanh((S - center) / width))


@dataclass
class LocalVolBoundary:
    """Exercise boundary b(t) tabulated on a grid of calendar times, ascending."""

    t1: float
    times: np.ndarray
    boundary: np.ndarray

    def at_tau(self, tau: np.ndarray | float) -> np.ndarray | float:
        """Boundary at time t = t1 - tau, linear interpolation (tau = time
        left in the pre-dividend exercise window, Section 9/10)."""
        t = self.t1 - np.asarray(tau, dtype=float)
        return np.interp(t, self.times, self.boundary)


def _crank_nicolson_step(
    P: np.ndarray, S: np.ndarray, sigma: np.ndarray, r: float,
    d_tau: float, theta: float, obstacle: np.ndarray,
) -> np.ndarray:
    """One backward step of d P/d tau = 1/2 sigma(S)^2 P_SS + r S P_S - r P,
    theta-weighted (theta=1 fully implicit, theta=0.5 Crank-Nicolson),
    projected onto ``obstacle`` via Brennan-Schwartz."""
    n = len(S)
    dy = S[1] - S[0]
    alpha = 0.5 * sigma ** 2 / dy ** 2       # diffusion coefficient / dy^2
    beta = r * S / (2.0 * dy)                # drift coefficient / (2 dy)

    sub_L = alpha - beta    # coefficient of P_{i-1} in L(P)
    diag_L = -2.0 * alpha - r
    sup_L = alpha + beta    # coefficient of P_{i+1} in L(P)

    a = -theta * d_tau * sub_L
    b = 1.0 - theta * d_tau * diag_L
    c = -theta * d_tau * sup_L

    # Explicit (1-theta) part of L applied to the current P, interior nodes.
    L_P = np.empty(n)
    L_P[1:-1] = (sub_L[1:-1] * P[:-2] + diag_L[1:-1] * P[1:-1] + sup_L[1:-1] * P[2:])
    rhs = P + (1.0 - theta) * d_tau * L_P
    rhs[0] = obstacle[0]
    rhs[-1] = 0.0  # deep out of the money: put value -> 0

    b[0], c[0] = 1.0, 0.0
    a[-1], b[-1] = 0.0, 1.0
    return _brennan_schwartz(a, b, c, rhs, obstacle)


def solve_boundary_local_vol(
    K: float, r: float, T: float, d_date: float, d_amount: float,
    sigma_fn,
    *, s_min: float, s_max: float, n_space: int,
    n_time_post: int, n_time_mid: int, n_time_edge: int,
    edge_window: float, tau_min: float,
) -> LocalVolBoundary:
    """American put exercise boundary near the edge of the pre-dividend dead
    zone, under local volatility ``sigma_fn(S)`` (paper Section 10).

    Backward induction in three segments: [d_date, T] (post-dividend window),
    [t1 - edge_window, d_date] with the dividend applied as a grid shift at
    d_date, and a geometrically-clustered sub-grid on the last ``edge_window``
    years before t1 (the pre-dividend dead-zone edge, Section 9) to resolve
    the boundary down to ``tau_min`` years before t1. t1 is located from the
    same deterministic discounted-strike condition as the Bachelier case
    (Theorem 1 / Corollary 2 do not depend on volatility): t1 = d - (1/r)
    log(1 + D/K).
    """
    t1 = d_date - np.log(1.0 + d_amount / K) / r
    assert 0.0 < t1 < d_date, "t1 must fall strictly inside the pre-dividend interval"

    S = np.linspace(s_min, s_max, n_space)
    sigma = sigma_fn(S)
    assert np.all(sigma > 0.0)

    # --- Segment 1: [d_date, T], terminal payoff (K - S)_+, obstacle (K-S)_+.
    P = np.maximum(K - S, 0.0)
    times1 = np.linspace(d_date, T, n_time_post + 1)[::-1]  # descending T -> d_date
    for i in range(len(times1) - 1):
        d_tau = times1[i] - times1[i + 1]
        theta = 1.0 if i < 2 else 0.5  # Rannacher start at expiry
        obstacle = np.maximum(K - S, 0.0)
        P = _crank_nicolson_step(P, S, sigma, r, d_tau, theta, obstacle)

    # --- Dividend shift: P(d-, S) = P(d, S - D). Deep ITM/OTM of the shifted
    # argument S - D can fall outside [s_min, s_max]; there the true value is
    # the known asymptote (intrinsic K - (S-D) deep ITM, 0 deep OTM) rather
    # than a flat extrapolation of the nearest grid value, which would create
    # a spurious kink next to the domain edge.
    shifted = S - d_amount
    P = np.where(
        shifted < S[0], np.maximum(K - shifted, 0.0),
        np.where(shifted > S[-1], 0.0, np.interp(shifted, S, P)),
    )

    # --- Segment 2: [t1, d_date], moderate resolution, no further dividends;
    # Rannacher restart right after the dividend kink. This carries the
    # solution through the whole dead zone down to exactly t1, the edge
    # where the exercise window reopens (Section 9).
    times2 = np.linspace(t1, d_date, n_time_mid + 1)[::-1]
    for i in range(len(times2) - 1):
        d_tau = times2[i] - times2[i + 1]
        theta = 1.0 if i < 2 else 0.5
        obstacle = np.maximum(K - S, 0.0)
        P = _crank_nicolson_step(P, S, sigma, r, d_tau, theta, obstacle)

    # --- Segment 3: continue backward induction from t1 into the window,
    # with a sub-grid in tau = t1 - t clustered near the singular edge tau=0
    # (cubic clustering, as in the Bachelier edge computation of Section 9:
    # src.edge_asymptotics.numerical_boundary_near_edge). This resolves the
    # boundary b(t1 - tau) down to the smallest tau the grid reaches.
    frac = np.linspace(0.0, 1.0, n_time_edge + 1)
    taus = edge_window * frac ** 3  # ascending tau: 0 -> edge_window
    assert taus[1] <= tau_min * 10.0, (
        "n_time_edge too coarse to approach tau_min near the dead-zone edge"
    )
    times3 = t1 - taus  # descending t: t1 -> t1 - edge_window
    boundary_times = [t1]
    boundary_vals = [_extract_boundary(P, S, np.maximum(K - S, 0.0))]
    for i in range(1, len(times3)):
        d_tau = taus[i] - taus[i - 1]
        theta = 1.0 if i <= 2 else 0.5  # Rannacher restart at the new edge
        obstacle = np.maximum(K - S, 0.0)
        P = _crank_nicolson_step(P, S, sigma, r, d_tau, theta, obstacle)
        boundary_times.append(times3[i])
        boundary_vals.append(_extract_boundary(P, S, obstacle))

    times = np.array(boundary_times)
    vals = np.array(boundary_vals)
    order = np.argsort(times)
    return LocalVolBoundary(t1=t1, times=times[order], boundary=vals[order])


def _extract_boundary(P: np.ndarray, S: np.ndarray, obstacle: np.ndarray, tol: float = 1e-7) -> float:
    """Largest S with P(S) == obstacle(S) (the free boundary), located by
    linear interpolation of the time-value P - obstacle across its zero
    crossing (sub-grid resolution)."""
    gap = P - obstacle
    active = gap <= tol
    if not active[0]:
        return float(S[0])
    if np.all(active):
        return float(S[-1])
    idx = np.argmax(~active)  # first inactive node
    i0, i1 = idx - 1, idx
    g0, g1 = gap[i0], gap[i1]
    if g1 == g0:
        return float(S[i0])
    frac = (tol - g0) / (g1 - g0)
    return float(S[i0] + frac * (S[i1] - S[i0]))
