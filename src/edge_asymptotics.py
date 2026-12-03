"""Exercise-boundary asymptotics at the edge of a dead zone (paper Section 9).

Custom implementation (paper Section 9, Theorems 14/19, Proposition 17): these
formulas are specific to the Bachelier dead-zone geometry, so no library
implements them; they are coded directly from the equations.

Notation follows the paper: a single-dividend contract has one exercise
window ending at ``t1``, a dead zone ``(t1, d)`` of length ``Delta = d - t1``,
and ``Sigma = s_{t1}(d)`` is the standard deviation of the gains process
across the dead zone. ``B_* = b(d)`` is the boundary at the start of the
post-dividend window. ``tau = t1 - t`` is the time left in the pre-dividend
window.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.stats import norm

from src.bachelier import DividendSchedule, discounted_strike, exercise_windows, s_t, variance
from src.integral_equation import BoundarySolution, _brennan_schwartz
from numpy.polynomial.legendre import leggauss


@dataclass(frozen=True)
class DeadZoneEdge:
    """Geometry of the dead zone preceding dividend ``d`` (paper Section 9)."""

    t1: float    # end of the pre-dividend exercise window
    d: float     # ex-dividend date
    Delta: float  # dead-zone length, d - t1
    Sigma: float  # s_{t1}(d), standard deviation of the gains process across it
    k_d: float    # discounted strike (incl. dividend) at d, k(d)


def dead_zone_edge(K: float, r: float, nu: float, T: float, div: DividendSchedule) -> DeadZoneEdge:
    """Locate the single dead zone of a one-dividend contract (Theorem 1 /
    Corollary 2), and compute Sigma = s_{t1}(d)."""
    assert div.n == 1, "dead_zone_edge assumes exactly one dividend"
    d = float(div.dates[0])
    windows = exercise_windows(K, r, T, div)
    pre_windows = [w for w in windows if w.e <= d + 1e-9]
    assert pre_windows, "no pre-dividend window found: the dead zone has zero length"
    t1 = pre_windows[0].e
    Delta = d - t1
    Sigma = float(s_t(t1, d, r, nu))
    k_d = float(discounted_strike(d, K, r, div))
    return DeadZoneEdge(t1=t1, d=d, Delta=Delta, Sigma=Sigma, k_d=k_d)


def delta_of_t(t: np.ndarray | float, K: float, r: float, edge: DeadZoneEdge) -> np.ndarray | float:
    """delta(t) = k(t) - k(d) = K(e^{-rt} - e^{-r t1}) (paper Section 9): the
    dividend contribution C_prev cancels because t and t1 are both strictly
    before the dividend date, so k(t1) = k(d) on the dead zone (m is flat)."""
    t = np.asarray(t, dtype=float)
    return K * (np.exp(-r * t) - np.exp(-r * edge.t1))


# ---------------------------------------------------------------------------
# Vectorised evaluation of the early-exercise-premium price P(t, y) (Theorem 7,
# Eq. 10), reusing a solved BoundarySolution but avoiding per-call spline
# rebuilds so it can be evaluated at the thousands of (t, y) pairs this module
# needs (Gaussian convolutions, backward induction).
# ---------------------------------------------------------------------------

def price_vectorized(sol: BoundarySolution, t: float, y: np.ndarray, *, n_gauss: int = 64) -> np.ndarray:
    """P(t, y) for a scalar t and an array of gains levels y, via Theorem 7's
    early-exercise premium, with the window splines built once."""
    K, r, nu, T = sol.K, sol.r, sol.nu, sol.T
    y = np.asarray(y, dtype=float)
    m_T = discounted_strike(T, K, r, sol.div)
    s_T = float(s_t(t, T, r, nu))
    diff = m_T - y
    euro = np.where(s_T > 0, diff * norm.cdf(diff / max(s_T, 1e-300)) + s_T * norm.pdf(diff / max(s_T, 1e-300)),
                     np.maximum(diff, 0.0))

    xi, w_gl = leggauss(n_gauss)
    splines = [CubicSpline(sol.node_times[k], sol.node_values[k]) for k in range(len(sol.windows))]
    premium = np.zeros_like(y)
    for k, w in enumerate(sol.windows):
        lo, hi = max(w.a, t), w.e
        if hi <= lo:
            continue
        u = lo + 0.5 * (xi + 1.0) * (hi - lo)
        b_u = splines[k](u)
        s_tu = s_t(t, u, r, nu)
        # Phi((b_u - y)/s_tu), broadcast over (n_gauss, n_y)
        z = (b_u[:, None] - y[None, :]) / s_tu[:, None]
        integrand = r * K * np.exp(-r * u)[:, None] * norm.cdf(z)
        premium += 0.5 * (hi - lo) * np.sum(w_gl[:, None] * integrand, axis=0)
    return euro + premium


def time_value_g(sol: BoundarySolution, d: float, k_d: float, w: np.ndarray) -> np.ndarray:
    """g(w) = P(d, w) - (k(d) - w), the time value of the put just after the
    ex-date (paper Section 9.1, above Eq. 21)."""
    w = np.asarray(w, dtype=float)
    return price_vectorized(sol, d, w) - (k_d - w)


def gaussian_convolution(g: Callable[[np.ndarray], np.ndarray], y: np.ndarray, sigma: float,
                          n_hermite: int = 40) -> np.ndarray:
    """H(t, y) = E[g(y + sigma Z)], Z ~ N(0,1) (paper Eq. 21), by Gauss-Hermite
    quadrature (probabilists' convention)."""
    y = np.asarray(y, dtype=float)
    if sigma <= 1e-12:
        return np.asarray(g(y), dtype=float)
    nodes, weights = hermegauss(n_hermite)
    weights = weights / np.sqrt(2.0 * np.pi)
    total = np.zeros_like(y)
    for xk, wk in zip(nodes, weights):
        total = total + wk * np.asarray(g(y + sigma * xk), dtype=float)
    return total


# ---------------------------------------------------------------------------
# Theorem 14: single-date bound c_d(t)
# ---------------------------------------------------------------------------

def single_date_bound(t: np.ndarray | float, K: float, r: float, nu: float, edge: DeadZoneEdge) -> np.ndarray | float:
    """c_d(t) = k(d) - Sigma_t * ell^{-1}(delta(t)/Sigma_t), Theorem 14 Eq. 19."""
    from src.bachelier import normal_loss_inverse
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    delta_t = np.atleast_1d(delta_of_t(t_arr, K, r, edge))
    sigma_t = np.atleast_1d(s_t(t_arr, edge.d, r, nu))
    z = normal_loss_inverse(delta_t / sigma_t)
    out = edge.k_d - sigma_t * np.atleast_1d(z)
    return out if np.ndim(t) else float(out[0])


# ---------------------------------------------------------------------------
# Proposition 17: single-Gaussian sandwich q(t)
# ---------------------------------------------------------------------------

def sandwich_q(t: float, K: float, r: float, nu: float, edge: DeadZoneEdge,
               g: Callable[[np.ndarray], np.ndarray], *, n_hermite: int = 40) -> tuple[float, float, float]:
    """Root q(t) of H(t, q) = delta(t) (Proposition 17), and the lower sandwich
    end q(t) - 2*Sigma*(tau/Delta)^(1/4), eta = Sigma*(tau/Delta)^(1/4)."""
    tau = edge.t1 - t
    sigma_t = float(s_t(t, edge.d, r, nu))
    delta_t = float(delta_of_t(t, K, r, edge))

    def H_scalar(y: float) -> float:
        return float(gaussian_convolution(g, np.array([y]), sigma_t, n_hermite=n_hermite)[0])

    # H(t, .) is continuous and strictly increasing from 0 to +inf (paper,
    # proof of Proposition 17); bracket the root by expanding outward.
    lo, hi = edge.k_d - 400.0, edge.k_d + 1.0
    while H_scalar(hi) < delta_t:
        hi += 50.0
    while H_scalar(lo) > delta_t:
        lo -= 50.0
    q = brentq(lambda y: H_scalar(y) - delta_t, lo, hi, xtol=1e-6)

    eta = edge.Sigma * (tau / edge.Delta) ** 0.25 if tau > 0 else 0.0
    return q, q - 2.0 * eta, eta


# ---------------------------------------------------------------------------
# Theorem 19: exact asymptotics B_* - Sigma*z
# ---------------------------------------------------------------------------

def asymptotic_boundary(tau: float, r: float, edge: DeadZoneEdge, B_star: float) -> dict:
    """Solve phi(z)/z^3 = eps(tau) = r*tau/(2*sinh(r*Delta)) for z > 0 (Eq.
    31), then b(t) ~ B_* - Sigma*z (Eq. 32), with the expanded form (Eq. 33)
    reported alongside for diagnostics."""
    eps = r * tau / (2.0 * np.sinh(r * edge.Delta))

    def f(z: float) -> float:
        return float(norm.pdf(z) / z ** 3 - eps)

    lo, hi = 1e-6, 2.0
    while f(hi) > 0:
        hi += 2.0
    z = brentq(f, lo, hi, xtol=1e-10)
    L = np.log(1.0 / eps)
    b_expansion = B_star - edge.Sigma * np.sqrt(2.0 * L) + edge.Sigma * (3.0 * np.log(2.0 * L) + np.log(2.0 * np.pi)) / (2.0 * np.sqrt(2.0 * L))
    return {"z": z, "eps": eps, "L": L, "boundary_exact_z": B_star - edge.Sigma * z, "boundary_expansion": b_expansion}


# ---------------------------------------------------------------------------
# Numerical boundary by backward induction near t1 (paper Section 9.1,
# "Numerical check")
# ---------------------------------------------------------------------------

def numerical_boundary_near_edge(
    K: float, r: float, nu: float, edge: DeadZoneEdge, sol_post: BoundarySolution,
    *, window_length: float = 0.02, n_time: int = 800, n_y: int = 1501,
    y_margin_lo: float = 80.0, y_margin_hi: float = 40.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Backward induction for P(t, y) on t in [t1 - window_length, t1], with
    terminal condition P(t1, y) = k(t1) - y + H(t1, y) (Lemma 15(c): waiting
    to d dominates every stop in the dead zone, so the post-dividend value is
    carried back by one Gaussian step across it), obstacle (k(t) - y)_+.

    Returns the exercise boundary b(t) = sup{y : P(t,y) = k(t)-y}, by cubic
    interpolation of the free boundary found at each time node.
    """
    t1, k_d = edge.t1, edge.k_d
    y = np.linspace(k_d - y_margin_lo, k_d + y_margin_hi, n_y)
    dy = y[1] - y[0]

    g = lambda w: time_value_g(sol_post, edge.d, k_d, w)
    H_t1 = gaussian_convolution(g, y, edge.Sigma, n_hermite=40)
    k_t1 = discounted_strike(t1, K, r, sol_post.div)
    P = k_t1 - y + H_t1  # terminal condition at tau = 0 (t = t1)

    # tau grid clustered near 0 (the singular edge), cubic spacing: ascending
    # tau means descending t = t1 - tau, i.e. marching backward from t1.
    frac = np.linspace(0.0, 1.0, n_time + 1)
    tau_nodes = window_length * frac ** 3

    # The terminal boundary is where P equals the obstacle at tau=0: the
    # largest y at which the put is still worth its intrinsic value. Restrict
    # the search to the strictly in-the-money region (obstacle > 0); far
    # out-of-the-money grid points have obstacle == 0 and would otherwise be
    # spuriously flagged as exercise points once the Dirichlet far-field
    # condition pins P to that same zero value.
    obstacle0 = k_t1 - y
    itm0 = (obstacle0 > 1e-8) & (P <= obstacle0 + 1e-9)
    boundary_t: list[float] = [t1]
    boundary_b: list[float] = [float(y[itm0][-1]) if np.any(itm0) else float(y[0])]

    lam = 0.5 * nu ** 2 / dy ** 2
    for i in range(1, len(tau_nodes)):
        tau_hi, tau_lo = tau_nodes[i], tau_nodes[i - 1]
        d_tau = tau_hi - tau_lo
        t_hi = t1 - tau_lo
        t_lo = t1 - tau_hi
        obstacle = np.maximum(discounted_strike(t_lo, K, r, sol_post.div) - y, 0.0)

        theta = 1.0 if i <= 2 else 0.5  # Rannacher smoothing at the start
        a = -theta * lam * d_tau * np.ones(n_y)
        b = 1.0 + 2.0 * theta * lam * d_tau * np.ones(n_y)
        c = -theta * lam * d_tau * np.ones(n_y)
        rhs = P + (1.0 - theta) * lam * d_tau * (np.r_[P[1:], P[-1]] - 2.0 * P + np.r_[P[0], P[:-1]])
        b[0], c[0], rhs[0] = 1.0, 0.0, obstacle[0]
        a[-1], b[-1], rhs[-1] = 0.0, 1.0, obstacle[-1]

        P = _brennan_schwartz(a, b, c, rhs, obstacle)
        itm = (obstacle > 1e-8) & (P <= obstacle + 1e-9)
        b_t = float(y[itm][-1]) if np.any(itm) else float(y[0])
        boundary_t.append(t_lo)
        boundary_b.append(b_t)

    order = np.argsort(boundary_t)
    t_arr = np.array(boundary_t)[order]
    b_arr = np.array(boundary_b)[order]
    spline = CubicSpline(t_arr, b_arr)
    return lambda t: spline(np.clip(t, t_arr[0], t_arr[-1]))
