"""Experiment 2 core: the early-exercise premium and the Volterra integral
equation for the exercise boundary (paper Section 5, Theorem 7, Eq. 10-11).

Custom implementation (paper Eq. 10-11): no library solves this model-specific
free-boundary Volterra equation, so it is coded directly from the formulas,
using a fixed-point (Picard / Anderson) iteration on Chebyshev-Lobatto nodes
per exercise window, with the integral in Eq. 11 evaluated by Gauss-Legendre
quadrature (paper Section 11 implementation notes: "Chebyshev nodes on each
window" and "Gauss-Legendre quadrature"). The paper does not fully specify the
grading of the quadrature; this module uses plain Gauss-Legendre per window
sub-interval, which is accurate at the node counts used here (see tests).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.interpolate import CubicSpline
from scipy.stats import norm

from src.bachelier import (
    DividendSchedule,
    Window,
    discounted_strike,
    exercise_windows,
    normal_put,
    running_max_m,
    s_t,
    variance,
)


def _chebyshev_lobatto(a: float, e: float, n: int) -> np.ndarray:
    """n Chebyshev-Gauss-Lobatto nodes on [a, e], ascending, including both
    endpoints. Clusters near both ends, where the boundary can vary fastest."""
    k = np.arange(n)
    x = -np.cos(np.pi * k / (n - 1))  # in [-1, 1], ascending
    return a + 0.5 * (x + 1.0) * (e - a)


@dataclass
class BoundarySolution:
    K: float
    r: float
    nu: float
    T: float
    div: DividendSchedule
    windows: list[Window]
    node_times: list[np.ndarray]   # per window, ascending
    node_values: list[np.ndarray]  # b(t) at node_times, per window
    n_iter: int
    residual: float

    def boundary(self, t: np.ndarray | float) -> np.ndarray | float:
        """Interpolated exercise boundary b(t) for t within an exercise window."""
        t_arr = np.atleast_1d(np.asarray(t, dtype=float))
        out = np.full(t_arr.shape, np.nan)
        for w, times, values in zip(self.windows, self.node_times, self.node_values):
            mask = (t_arr >= w.a - 1e-9) & (t_arr <= w.e + 1e-9)
            if np.any(mask):
                spline = CubicSpline(times, values)
                out[mask] = spline(np.clip(t_arr[mask], times[0], times[-1]))
        return out if np.ndim(t) else float(out[0])


def solve_boundary(
    K: float, r: float, nu: float, T: float, div: DividendSchedule,
    *, n_nodes: int = 40, n_gauss: int = 32, tol: float = 1e-10, maxiter: int = 200,
    anderson_depth: int = 5,
) -> BoundarySolution:
    """Solve the Volterra equation (11) for b(t) on the union of exercise
    windows W, by fixed-point (Anderson-accelerated Picard) iteration:

        b(t) <- [m(t) - m(T) Phi(zeta) - s_t(T) phi(zeta) - I(t)] / Phi(-zeta)
        zeta = (m(T) - b(t)) / s_t(T)
        I(t) = integral_t^T 1_W(u) r K e^{-ru} Phi((b(u)-b(t))/s_t(u)) du

    b(T) = m(T) exactly (no time value left at expiry) and is held fixed.
    """
    windows = exercise_windows(K, r, T, div)
    m_T = discounted_strike(T, K, r, div)

    node_times = [_chebyshev_lobatto(w.a, w.e, n_nodes) for w in windows]
    # Initial guess: the discounted strike itself (boundary below the strike).
    node_values = [discounted_strike(times, K, r, div) for times in node_times]
    # Fix the very last node (t = T, in the last window) to m(T).
    node_values[-1][-1] = m_T

    xi, w_gl = leggauss(n_gauss)  # Gauss-Legendre nodes/weights on [-1, 1]

    flat_free = []  # (window index, node index) of nodes that are updated
    for j, times in enumerate(node_times):
        for i in range(len(times)):
            if j == len(windows) - 1 and i == len(times) - 1:
                continue  # t = T is fixed
            flat_free.append((j, i))

    def fixed_point_map(x_vec: np.ndarray) -> np.ndarray:
        """One Picard step g = G(x) of the Volterra fixed-point map."""
        for (j, i), val in zip(flat_free, x_vec):
            node_values[j][i] = val
        splines = [CubicSpline(node_times[j], node_values[j]) for j in range(len(windows))]
        g = np.empty_like(x_vec)
        for idx, (j, i) in enumerate(flat_free):
            t = node_times[j][i]
            b_t = node_values[j][i]
            s_T = s_t(t, T, r, nu)
            zeta = (m_T - b_t) / s_T
            m_t = running_max_m(t, K, r, T, div)
            I_t = 0.0
            for k, w in enumerate(windows):
                lo, hi = max(w.a, t), w.e
                if hi <= lo:
                    continue
                u = lo + 0.5 * (xi + 1.0) * (hi - lo)
                b_u = splines[k](u)
                integrand = r * K * np.exp(-r * u) * norm.cdf((b_u - b_t) / s_t(t, u, r, nu))
                I_t += 0.5 * (hi - lo) * np.sum(w_gl * integrand)
            g[idx] = (m_t - m_T * norm.cdf(zeta) - s_T * norm.pdf(zeta) - I_t) / norm.cdf(-zeta)
        return g

    # Anderson(m) acceleration (type-I, beta=1) of the Picard map above, with a
    # damped-Picard fallback whenever the least-squares mixing step is
    # ill-conditioned (standard safeguard for Anderson acceleration).
    x = np.array([node_values[j][i] for j, i in flat_free])
    residual_hist: list[np.ndarray] = []
    g_hist: list[np.ndarray] = []
    residual = np.inf
    n_iter = 0
    for n_iter in range(1, maxiter + 1):
        g = fixed_point_map(x)
        res = g - x
        residual = float(np.max(np.abs(res)))
        if residual < tol:
            x = g
            break

        residual_hist.append(res)
        g_hist.append(g)
        if len(residual_hist) > anderson_depth + 1:
            residual_hist.pop(0)
            g_hist.pop(0)

        if len(residual_hist) >= 2:
            dR = np.array([residual_hist[i] - residual_hist[-1] for i in range(len(residual_hist) - 1)]).T
            try:
                gamma, *_ = np.linalg.lstsq(dR, res, rcond=None)
                dG = np.array([g_hist[i] - g_hist[-1] for i in range(len(g_hist) - 1)]).T
                x_new = g - dG @ gamma
            except np.linalg.LinAlgError:
                x_new = 0.5 * x + 0.5 * g
        else:
            x_new = 0.5 * x + 0.5 * g
        x = x_new

    for (j, i), val in zip(flat_free, x):
        node_values[j][i] = val

    return BoundarySolution(
        K=K, r=r, nu=nu, T=T, div=div, windows=windows,
        node_times=node_times, node_values=node_values,
        n_iter=n_iter, residual=residual,
    )


def price(sol: BoundarySolution, t: float, y: float, *, n_gauss: int = 64) -> float:
    """American put price P(t, y) via the early-exercise premium (Theorem 7,
    Eq. 10): European value B(m(T), y, s_t(T)) plus the exercise premium."""
    K, r, nu, T = sol.K, sol.r, sol.nu, sol.T
    m_T = discounted_strike(T, K, r, sol.div)
    s_T = s_t(t, T, r, nu)
    euro = normal_put(m_T, y, s_T)

    xi, w_gl = leggauss(n_gauss)
    splines = [CubicSpline(sol.node_times[k], sol.node_values[k]) for k in range(len(sol.windows))]
    premium = 0.0
    for k, w in enumerate(sol.windows):
        lo, hi = max(w.a, t), w.e
        if hi <= lo:
            continue
        u = lo + 0.5 * (xi + 1.0) * (hi - lo)
        b_u = splines[k](u)
        s_tu = s_t(t, u, r, nu)
        integrand = r * K * np.exp(-r * u) * norm.cdf((b_u - y) / s_tu)
        premium += 0.5 * (hi - lo) * np.sum(w_gl * integrand)
    return float(euro + premium)


def european_put(sol_or_params, t: float, y: float) -> float:
    """European (no early exercise) counterpart B(m(T), y, s_t(T))."""
    K, r, nu, T, div = sol_or_params.K, sol_or_params.r, sol_or_params.nu, sol_or_params.T, sol_or_params.div
    m_T = discounted_strike(T, K, r, div)
    s_T = s_t(t, T, r, nu)
    return float(normal_put(m_T, y, s_T))


# ---------------------------------------------------------------------------
# Independent PDE benchmark (paper Section 11: Crank-Nicolson/Brennan-Schwartz
# in variance time) used to cross-check the integral-equation reference price.
# ---------------------------------------------------------------------------

def pde_reference_price(
    K: float, r: float, nu: float, T: float, div: DividendSchedule, y0: float,
    *, n_time: int = 2000, n_space: int = 4000, n_std: float = 8.0,
) -> float:
    """American put price at (t=0, y=y0) solved on a Crank-Nicolson grid in
    variance time s = v(t) (paper Section 11: "Crank-Nicolson/Brennan-Schwartz
    solver in variance time ... Rannacher start").

    Custom implementation (paper Section 11): the discounted gains process
    X_t is, in variance time s, a driftless Brownian motion (Section 1,
    Eq. 2), so the American-put obstacle problem becomes the standard heat
    equation d P/d tau = 1/2 d^2P/dy^2 (tau = v(T) - s is time to expiry in
    variance units) with obstacle (k(t(s)) - y)_+. Solved by the
    Brennan-Schwartz algorithm (a single forward-elimination /
    backward-substitution sweep per step, projecting onto the obstacle during
    back-substitution -- no outer PSOR iteration is needed), with two
    half-step fully-implicit (Rannacher) steps at the start to damp the
    Crank-Nicolson oscillations from the non-smooth payoff.
    """
    v_T = variance(T, r, nu)
    y_width = n_std * np.sqrt(v_T)
    y_min, y_max = min(y0, K) - y_width, max(y0, K) + y_width
    y = np.linspace(y_min, y_max, n_space)
    dy = y[1] - y[0]

    # Grid of variance-time steps: place one node exactly at every dividend
    # date (a kink of k(t) and of the obstacle) so Rannacher damping is
    # applied right after each kink, matching "time nodes on every kink of m".
    div_s = sorted(variance(d, r, nu) for d in div.dates.tolist())
    kinks = sorted({0.0, *div_s, v_T})
    s_nodes: list[float] = []
    for lo, hi in zip(kinks[:-1], kinks[1:]):
        n_seg = max(2, round(n_time * (hi - lo) / v_T))
        seg = np.linspace(lo, hi, n_seg + 1)
        s_nodes.extend(seg[:-1].tolist())
    s_nodes.append(v_T)
    s_nodes = np.array(sorted(set(s_nodes)))

    def t_of_s(s: np.ndarray) -> np.ndarray:
        """Invert v(t) = nu^2 (1-e^{-2rt})/(2r) for t (Eq. 2)."""
        s = np.clip(s, 0.0, v_T)
        return -np.log(np.maximum(1.0 - 2.0 * r * s / nu ** 2, 1e-15)) / (2.0 * r)

    # P(T, y) = (k(T) - y)_+ at s = v_T (tau = 0).
    k_T = discounted_strike(T, K, r, div)
    P = np.maximum(k_T - y, 0.0)

    is_div_date = {round(float(s), 12) for s in div_s}
    theta_default = 0.5  # Crank-Nicolson
    lam = 0.5 / dy ** 2  # coefficient of the tridiagonal Laplacian, 1/2 d^2/dy^2

    for i in range(len(s_nodes) - 1, 0, -1):
        s_hi, s_lo = s_nodes[i], s_nodes[i - 1]
        d_tau = s_hi - s_lo  # step backward in variance time (forward in tau)
        obstacle = np.maximum(discounted_strike(t_of_s(s_lo), K, r, div) - y, 0.0)

        # Rannacher smoothing: the two steps right after expiry and right
        # after each dividend kink (non-smooth points of the obstacle) use a
        # fully-implicit (theta=1) step instead of Crank-Nicolson.
        near_kink = (round(float(s_hi), 12) in is_div_date) or (i == len(s_nodes) - 1)
        theta = 1.0 if near_kink else theta_default

        a = -theta * lam * d_tau * np.ones(n_space)
        b = 1.0 + 2.0 * theta * lam * d_tau * np.ones(n_space)
        c = -theta * lam * d_tau * np.ones(n_space)
        rhs = P + (1.0 - theta) * lam * d_tau * (
            np.r_[P[1:], P[-1]] - 2.0 * P + np.r_[P[0], P[:-1]]
        )
        # Dirichlet boundary conditions: deep in the money P = k - y (exercise
        # certain), deep out of the money P = 0 (exercise never optimal).
        b[0], c[0], rhs[0] = 1.0, 0.0, obstacle[0]
        a[-1], b[-1], rhs[-1] = 0.0, 1.0, obstacle[-1]

        P = _brennan_schwartz(a, b, c, rhs, obstacle)

    idx = np.searchsorted(y, y0)
    idx = np.clip(idx, 1, n_space - 1)
    y0_, y1_ = y[idx - 1], y[idx]
    weight = (y0 - y0_) / (y1_ - y0_)
    return float(P[idx - 1] * (1.0 - weight) + P[idx] * weight)


def _brennan_schwartz(a: np.ndarray, b: np.ndarray, c: np.ndarray,
                       rhs: np.ndarray, obstacle: np.ndarray) -> np.ndarray:
    """Solve the tridiagonal LCP min(A x - rhs, x - obstacle) = 0 by the
    Brennan-Schwartz algorithm: forward elimination of the tridiagonal system,
    then backward substitution projected onto the obstacle at every node."""
    n = len(b)
    b_mod = b.copy()
    rhs_mod = rhs.copy()
    for i in range(1, n):
        w = a[i] / b_mod[i - 1]
        b_mod[i] = b[i] - w * c[i - 1]
        rhs_mod[i] = rhs[i] - w * rhs_mod[i - 1]
    x = np.empty(n)
    x[-1] = max(rhs_mod[-1] / b_mod[-1], obstacle[-1])
    for i in range(n - 2, -1, -1):
        val = (rhs_mod[i] - c[i] * x[i + 1]) / b_mod[i]
        x[i] = max(val, obstacle[i])
    return x
