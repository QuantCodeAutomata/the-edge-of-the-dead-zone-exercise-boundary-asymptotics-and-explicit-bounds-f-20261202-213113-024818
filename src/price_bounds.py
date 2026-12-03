"""Explicit price bounds for the American put with cash dividends (paper
Sections 6-8, Theorems 9, 11, 12, 13).

Custom implementation (paper Eq. 13-18): no library prices "stop at first
touch of a straight line in variance time" policies or their certified
continuation, so both are coded directly from the theorems.

- ``pi_of_boundary`` evaluates the early-exercise-premium functional Pi(c) of
  Eq. 13 for an arbitrary candidate boundary c, used by both bound types.
- ``single_date_upper_bound`` implements the closed-form single-date bound of
  Theorem 9(b) and the resulting upper bound U_1 = Pi(c_bar).
- ``pre_dividend_premium_bound`` implements the Corollary 8 bound on the
  pre-dividend premium.
- ``window_value`` implements the recursive line-rule value V_j of Theorem 13
  (Eq. 18); with a single window this is exactly Theorem 11. Windows are
  solved backward (``solve_backward``), each one linked to the next through a
  Gaussian average across the intervening dead zone.
- ``optimize_line_rules`` chooses one line per window (one joint
  Nelder-Mead optimisation over all 2J parameters) to maximise the resulting
  lower bound, giving L^L = max V_1(a_1, S0) <= P_A (Theorem 13).
- ``certified_upper_bound`` implements Theorem 12: at each node of a window,
  bisect for the smallest y at which the already-optimised rule's own value
  exceeds the payoff by the certification threshold; Pi of the resulting
  boundary bound c^L is the upper bound U^L >= P_A.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from numpy.polynomial.legendre import leggauss
from scipy.optimize import brentq, minimize
from scipy.special import log_ndtr
from scipy.stats import norm

from src.bachelier import (
    DividendSchedule,
    Window,
    discounted_strike,
    exercise_windows,
    normal_loss_inverse,
    normal_put,
    s_t,
    variance,
    variance_inverse,
)


# ---------------------------------------------------------------------------
# Eq. 13: Pi(c) = B(m(T), x, sqrt(v(T))) + int_W rKe^{-ru} Phi((c(u)-x)/s_0(u)) du
# ---------------------------------------------------------------------------

def pi_of_boundary(
    c: Callable[[np.ndarray], np.ndarray], K: float, r: float, nu: float, T: float,
    div: DividendSchedule, x: float, *, n_gauss: int = 96,
) -> float:
    """Theorem 9(a)/Eq. 13: the price of the boundary-bound policy c, evaluated
    from time 0 at gains level x. Monotone in c, exact (= P_A) at c = b."""
    windows = exercise_windows(K, r, T, div)
    m_T = discounted_strike(T, K, r, div)
    s_T = s_t(0.0, T, r, nu)
    euro = float(normal_put(m_T, x, s_T))
    xi, w_gl = leggauss(n_gauss)
    premium = 0.0
    for w in windows:
        lo, hi = w.a, w.e
        if hi <= lo:
            continue
        u = lo + 0.5 * (xi + 1.0) * (hi - lo)
        c_u = np.asarray(c(u), dtype=float)
        s_0u = s_t(0.0, u, r, nu)
        integrand = r * K * np.exp(-r * u) * norm.cdf((c_u - x) / s_0u)
        premium += 0.5 * (hi - lo) * float(np.sum(w_gl * integrand))
    return euro + premium


# ---------------------------------------------------------------------------
# Theorem 9(b): single-date upper bound c_u(t), and c_bar = min_u c_u
# ---------------------------------------------------------------------------

def single_date_bound(
    t: np.ndarray | float, K: float, r: float, nu: float, T: float, div: DividendSchedule,
    *, n_candidates: int = 60,
) -> np.ndarray | float:
    """c_bar(t) = min_u c_u(t), c_u(t) = k(u) - s_t(u) * ell^{-1}((k(t)-k(u))/s_t(u))
    minimised over anchor dates u in (t, T] with k(u) < k(t) (Theorem 9(b),
    Eq. 14). The minimum is approximated over a fine grid of anchors plus the
    dividend dates and T, which are always admissible since k decreases
    strictly between dividends."""
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.full(t_arr.shape, np.inf)
    anchors_fixed = sorted({T, *div.dates.tolist()})
    for idx, ti in enumerate(t_arr):
        k_t = discounted_strike(ti, K, r, div)
        grid = np.linspace(ti, T, n_candidates)[1:]
        candidates = sorted(set(grid.tolist()) | set(a for a in anchors_fixed if a > ti))
        best = np.inf
        for u in candidates:
            k_u = discounted_strike(u, K, r, div)
            if k_u >= k_t:
                continue
            s_tu = s_t(ti, u, r, nu)
            if s_tu <= 0:
                continue
            val = k_u - s_tu * normal_loss_inverse((k_t - k_u) / s_tu)
            best = min(best, val)
        out[idx] = best
    return out if np.ndim(t) else float(out[0])


def single_date_upper_bound(
    K: float, r: float, nu: float, T: float, div: DividendSchedule, x: float,
    *, n_gauss: int = 96, n_candidates: int = 60,
) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
    """U_1 = Pi(c_bar), the single-date upper bound of Theorem 9(b)."""
    c_bar = lambda u: single_date_bound(u, K, r, nu, T, div, n_candidates=n_candidates)
    return pi_of_boundary(c_bar, K, r, nu, T, div, x, n_gauss=n_gauss), c_bar


def pre_dividend_premium_bound(
    K: float, r: float, nu: float, T: float, t1: float, div: DividendSchedule, x: float,
    *, n_gauss: int = 96, n_candidates: int = 60,
) -> float:
    """Corollary 8: Pi_pre_bar, the closed-form upper bound on the exact
    pre-dividend premium Pi_pre = int_0^t1 rKe^{-ru} Phi((b(u)-x)/sqrt(v(u))) du,
    obtained by replacing b with the Theorem 9(b) bound c_bar (anchored on the
    full maturity T), integrated only over the pre-dividend window [0, t1]."""
    if t1 <= 0:
        return 0.0
    xi, w_gl = leggauss(n_gauss)
    u = 0.5 * (xi + 1.0) * t1
    c_bar_u = single_date_bound(u, K, r, nu, T, div, n_candidates=n_candidates)
    s_0u = s_t(0.0, u, r, nu)
    integrand = r * K * np.exp(-r * u) * norm.cdf((c_bar_u - x) / s_0u)
    return float(0.5 * t1 * np.sum(w_gl * integrand))


# ---------------------------------------------------------------------------
# Theorem 11 / Theorem 13: straight-line exercise rules in variance time
# ---------------------------------------------------------------------------

def _first_passage_cdf(u: np.ndarray, beta: float, s: np.ndarray) -> np.ndarray:
    """F_u(s) = Phi((beta s - u)/sqrt s) + exp(2 beta u) Phi(-(u + beta s)/sqrt s),
    the first-passage distribution of a Brownian motion with drift -beta
    started at u > 0, hit time of the line (paper Theorem 13, below Eq. 18).
    The second term is evaluated in log space (exp(a)*Phi(b) = exp(a+logPhi(b)))
    to avoid overflow in exp(2 beta u) for large beta u, a numerical safeguard
    the paper calls for explicitly (Section 8 implementation notes)."""
    s = np.asarray(s, dtype=float)
    u = np.asarray(u, dtype=float)
    sqrt_s = np.sqrt(np.maximum(s, 1e-300))
    term1 = norm.cdf((beta * s - u) / sqrt_s)
    log_term2 = 2.0 * beta * u + log_ndtr(-(u + beta * s) / sqrt_s)
    term2 = np.exp(log_term2)
    return np.where(s > 0, term1 + term2, 0.0)


def _killed_density(u: np.ndarray, w: np.ndarray, beta: float, S: float) -> np.ndarray:
    """q_u(w) = S^{-1/2} phi((w - u + beta S)/sqrt S) (1 - exp(-2uw/S)), the
    sub-probability density of surviving the window without touching the line
    (paper Theorem 11, reflection/killed density; reused with slope beta_j by
    Theorem 13). ``-expm1`` avoids cancellation for small 2uw/S."""
    u = np.asarray(u, dtype=float)
    w = np.asarray(w, dtype=float)
    if S <= 0:
        return np.zeros_like(w)
    dens = norm.pdf((w - u + beta * S) / np.sqrt(S)) / np.sqrt(S)
    survive = -np.expm1(-2.0 * u * w / S)
    return dens * np.maximum(survive, 0.0)


@dataclass
class WindowLine:
    """A straight exercise line L(s) = L_a + beta*s in variance time measured
    from the window start a (paper Section 7)."""

    window: Window
    L_a: float
    L_T: float

    def slope(self, r: float, nu: float) -> float:
        S_full = variance(self.window.e, r, nu) - variance(self.window.a, r, nu)
        return 0.0 if S_full <= 0 else (self.L_T - self.L_a) / S_full


def window_value(
    t: np.ndarray | float, y: np.ndarray | float, line: WindowLine,
    K: float, r: float, nu: float, T: float, div: DividendSchedule,
    continuation: Callable[[np.ndarray], np.ndarray], *, n_gauss: int = 64,
) -> np.ndarray | float:
    """V_j(t, y) of Theorem 13 Eq. 18 (with J=1 this is Theorem 11): the value
    of "never exercise before the window, then stop at first touch of
    ``line``, otherwise carry survivors into ``continuation`` at the window
    end". ``t`` is a scalar time within the window; ``y`` may be an array of
    gains levels."""
    a, e = line.window.a, line.window.e
    beta = line.slope(r, nu)
    v_a, v_e, v_t = variance(a, r, nu), variance(e, r, nu), variance(t, r, nu)
    L_t = line.L_a + beta * (v_t - v_a)
    k_t = discounted_strike(t, K, r, div)

    y_arr = np.atleast_1d(np.asarray(y, dtype=float))
    u = y_arr - L_t
    S = v_e - v_t
    out = np.where(u <= 0, k_t - y_arr, np.nan)
    active = u > 0
    if not np.any(active):
        return out if np.ndim(y) else float(out[0])

    u_a = u[active]
    if S <= 1e-12:
        out[active] = continuation(y_arr[active])
    else:
        g_S = discounted_strike(e, K, r, div) - line.L_T
        F_S = _first_passage_cdf(u_a, beta, np.full_like(u_a, S))
        term1 = g_S * F_S

        xi, w_gl = leggauss(n_gauss)
        s_nodes = 0.5 * (xi + 1.0) * S
        t_nodes = variance_inverse(v_t + s_nodes, r, nu)
        dk_dt = -r * K * np.exp(-r * t_nodes)
        dt_ds = 1.0 / (nu ** 2 * np.exp(-2.0 * r * t_nodes))
        g_prime = dk_dt * dt_ds - beta
        # F_nodes: shape (n_active, n_gauss)
        F_nodes = _first_passage_cdf(u_a[:, None], beta, s_nodes[None, :])
        integral_term = -0.5 * S * np.sum(w_gl[None, :] * g_prime[None, :] * F_nodes, axis=1)

        # q_u(w) peaks near w0 = max(u - beta*S, 0) with width ~ sqrt(S)
        # (reflection-principle density): centre the quadrature domain there
        # instead of spanning [0, u], which badly under-resolves the bump
        # whenever u is large relative to sqrt(S).
        w0 = np.maximum(u_a - beta * S, 0.0)
        half_width = 8.0 * np.sqrt(S) + 1.0
        w_lo = np.maximum(w0 - half_width, 0.0)
        w_hi = w0 + half_width
        w_nodes = w_lo[:, None] + 0.5 * (xi[None, :] + 1.0) * (w_hi - w_lo)[:, None]
        q_nodes = _killed_density(u_a[:, None], w_nodes, beta, S)
        cont_vals = continuation(line.L_T + w_nodes)
        cont_term = 0.5 * (w_hi - w_lo) * np.sum(w_gl[None, :] * q_nodes * cont_vals, axis=1)

        out[active] = term1 + integral_term + cont_term
    return out if np.ndim(y) else float(out[0])


def _gauss_hermite_mean(value_at: Callable[[np.ndarray], np.ndarray], z: np.ndarray,
                         sigma: float, n_hermite: int) -> np.ndarray:
    """E[value_at(z + sigma*Z)] for Z ~ N(0,1), by Gauss-Hermite quadrature
    (probabilists' convention, weight exp(-x^2/2)) -- the Gaussian average
    across a dead zone, C_j(z) = E[V_j(a_j, z + sigma_j Z)] (Theorem 13)."""
    if sigma <= 1e-12:
        return np.asarray(value_at(z), dtype=float)
    nodes, weights = hermegauss(n_hermite)
    weights = weights / np.sqrt(2.0 * np.pi)
    total = np.zeros_like(np.asarray(z, dtype=float))
    for xk, wk in zip(nodes, weights):
        total = total + wk * np.asarray(value_at(z + sigma * xk), dtype=float)
    return total


@dataclass
class LineRuleSolution:
    K: float
    r: float
    nu: float
    T: float
    div: DividendSchedule
    lines: list[WindowLine]
    value_fns: list[Callable[[float, np.ndarray], np.ndarray]]  # V_j(t, y), j=1..J
    # continuations[j] = C_{j+1}, the fixed value carried in from window j+1 (or
    # the terminal payoff for the last window); used unchanged by certified
    # continuation's "fresh line ... followed by the fixed later lines".
    continuations: list[Callable[[np.ndarray], np.ndarray]]
    lower_bound: float


def solve_backward(
    K: float, r: float, nu: float, T: float, div: DividendSchedule, S0: float,
    lines: list[WindowLine], *, n_gauss: int = 64, n_hermite: int = 20,
    z_grid: np.ndarray | None = None,
) -> LineRuleSolution:
    """Backward recursion of Theorem 13: build C_{J+1} (terminal payoff), then
    for j = J, ..., 1 the value function V_j from (18) and the dead-zone
    average C_j, down to the rule value at time 0, E[V_1(a_1, S0 + sqrt(v(a1)) Z)]."""
    J = len(lines)
    k_T = discounted_strike(T, K, r, div)
    if z_grid is None:
        # Range and resolution matter: C_j is only linearly interpolated, and
        # V_j(t, .) is convex, so a coarse chord over-estimates it between
        # nodes and inflates the reported lower bound above the true
        # supremum. +-6 sigma_T at 1601 points keeps that bias below 1e-3
        # (checked against an 801/3201-point refinement on the base case).
        sigma_T = np.sqrt(max(variance(T, r, nu), 1e-6))
        width = 6.0 * sigma_T
        z_grid = np.linspace(K - width, K + width, 1601)

    continuation: Callable[[np.ndarray], np.ndarray] = lambda z: np.maximum(k_T - np.asarray(z, dtype=float), 0.0)
    value_fns: list[Callable] = [None] * J  # type: ignore[list-item]
    continuations: list[Callable] = [None] * J  # type: ignore[list-item]
    for j in range(J - 1, -1, -1):
        line = lines[j]
        cont_captured = continuation
        continuations[j] = cont_captured

        def vfn(t, y, _line=line, _cont=cont_captured):
            return window_value(t, y, _line, K, r, nu, T, div, _cont, n_gauss=n_gauss)

        value_fns[j] = vfn
        if j > 0:
            prev_e_j = lines[j - 1].window.e
            sigma_dz = float(np.sqrt(max(variance(line.window.a, r, nu) - variance(prev_e_j, r, nu), 0.0)))
            a_j = line.window.a
            vals = _gauss_hermite_mean(lambda z, _a=a_j, _v=vfn: _v(_a, z), z_grid, sigma_dz, n_hermite)
            spline_grid = z_grid.copy()
            vals_arr = vals.copy()
            continuation = lambda z, _g=spline_grid, _v=vals_arr: np.interp(z, _g, _v)

    a1 = lines[0].window.a
    sigma0 = float(np.sqrt(max(variance(a1, r, nu), 0.0)))
    lb = float(_gauss_hermite_mean(lambda z: value_fns[0](a1, z), np.asarray(S0), sigma0, n_hermite))
    return LineRuleSolution(K=K, r=r, nu=nu, T=T, div=div, lines=lines, value_fns=value_fns,
                             continuations=continuations, lower_bound=lb)


def _warm_start_lines(
    K: float, r: float, nu: float, T: float, div: DividendSchedule,
    *, n_gauss: int = 64, n_hermite: int = 20, max_std: float = 3.0,
    maxiter: int = 150, z_grid: np.ndarray | None = None,
) -> list[WindowLine]:
    """Backward greedy warm start for ``optimize_line_rules`` (paper Section
    8): solves each window's 2-parameter line in turn, from the last window
    to the first, each one optimised against the already-fixed continuation
    from later windows, evaluated at the window's own discounted strike (a
    representative level, since the boundary runs just below it). A joint
    2J-parameter Nelder-Mead started cold (e.g. at every window's discounted
    strike) does not converge in a practical number of iterations once J
    exceeds one or two windows; starting the joint polish from this backward
    solution fixes that without changing what is optimised (Theorem 13 still
    maximises the rule value at S0 over all 2J parameters)."""
    windows = exercise_windows(K, r, T, div)
    J = len(windows)
    k_T = discounted_strike(T, K, r, div)
    if z_grid is None:
        sigma_T = np.sqrt(max(variance(T, r, nu), 1e-6))
        z_grid = np.linspace(K - 6.0 * sigma_T, K + 6.0 * sigma_T, 801)

    continuation: Callable[[np.ndarray], np.ndarray] = lambda z: np.maximum(k_T - np.asarray(z, dtype=float), 0.0)
    lines: list[WindowLine] = [None] * J  # type: ignore[list-item]
    for j in range(J - 1, -1, -1):
        w = windows[j]
        k_a = discounted_strike(w.a, K, r, div)
        k_e = discounted_strike(w.e, K, r, div)
        std_full = np.sqrt(max(variance(w.e, r, nu) - variance(w.a, r, nu), 1e-12))
        cont_captured = continuation

        def objective(params, _w=w, _cont=cont_captured, _k_a=k_a, _k_e=k_e, _std=std_full):
            L_a, L_T = params
            penalty = max(L_a - _k_a, 0.0) ** 2 + max(L_T - _k_e, 0.0) ** 2
            penalty += max(abs(L_T - L_a) - max_std * _std, 0.0) ** 2
            line = WindowLine(_w, L_a, L_T)
            try:
                val = float(window_value(_w.a, _k_a, line, K, r, nu, T, div, _cont, n_gauss=n_gauss))
            except Exception:
                val = -1e12
            return -(val - 1e3 * penalty)

        x0 = np.array([k_a - 0.15 * std_full, k_e - 0.15 * std_full])
        result = minimize(objective, x0, method="Nelder-Mead",
                           options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": maxiter, "adaptive": True})
        line = WindowLine(w, result.x[0], result.x[1])
        lines[j] = line
        if j > 0:
            prev_e = windows[j - 1].e

            def vfn(y, _w=w, _line=line, _cont=cont_captured):
                return window_value(_w.a, y, _line, K, r, nu, T, div, _cont, n_gauss=n_gauss)

            sigma_dz = float(np.sqrt(max(variance(w.a, r, nu) - variance(prev_e, r, nu), 0.0)))
            vals = _gauss_hermite_mean(vfn, z_grid, sigma_dz, n_hermite)
            spline_grid, vals_arr = z_grid.copy(), vals.copy()
            continuation = lambda z, _g=spline_grid, _v=vals_arr: np.interp(z, _g, _v)
    return lines


def optimize_line_rules(
    K: float, r: float, nu: float, T: float, div: DividendSchedule, S0: float,
    *, n_gauss: int = 64, n_hermite: int = 20, max_std: float = 3.0,
    maxiter: int | None = None, warm_start_maxiter: int = 150,
) -> LineRuleSolution:
    """Choose one line per exercise window to maximise the rule value at S0
    (Theorem 13), a joint optimisation over the 2J line parameters. Any choice
    of feasible lines gives a valid lower bound L^L <= P_A; the optimisation
    only improves how tight it is. Lines are kept feasible (paper Section 8
    safeguards: below the discounted strike, rising by at most ``max_std``
    standard deviations of the window) by a smooth penalty added to the
    (negated) objective. The joint search is started from ``_warm_start_lines``
    (a cheap backward per-window pass) rather than cold, which a plain
    2J-dimensional Nelder-Mead needs far more than a practical iteration
    budget to recover from once J > 1 (verified: a cold start left the J=5
    quarterly-dividend case at roughly a third of the warm-started value)."""
    windows = exercise_windows(K, r, T, div)
    J = len(windows)

    def strike_and_std(w: Window) -> tuple[float, float, float]:
        k_a = discounted_strike(w.a, K, r, div)
        k_e = discounted_strike(w.e, K, r, div)
        std_full = np.sqrt(max(variance(w.e, r, nu) - variance(w.a, r, nu), 1e-12))
        return k_a, k_e, std_full

    warm_lines = _warm_start_lines(K, r, nu, T, div, n_gauss=n_gauss, n_hermite=n_hermite,
                                    max_std=max_std, maxiter=warm_start_maxiter)
    x0 = np.array([v for line in warm_lines for v in (line.L_a, line.L_T)])

    def objective(params: np.ndarray) -> float:
        lines = []
        penalty = 0.0
        for j, w in enumerate(windows):
            L_a, L_T = params[2 * j], params[2 * j + 1]
            k_a, k_e, std_full = strike_and_std(w)
            penalty += max(L_a - k_a, 0.0) ** 2 + max(L_T - k_e, 0.0) ** 2
            penalty += max(abs(L_T - L_a) - max_std * std_full, 0.0) ** 2
            lines.append(WindowLine(w, L_a, L_T))
        try:
            sol = solve_backward(K, r, nu, T, div, S0, lines, n_gauss=n_gauss, n_hermite=n_hermite)
            value = sol.lower_bound
        except Exception:
            value = -1e12
        return -(value - 1e3 * penalty)

    maxiter_eff = 150 * len(x0) if maxiter is None else maxiter
    result = minimize(objective, x0, method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": maxiter_eff, "adaptive": True})
    best_x = result.x if -result.fun >= -objective(x0) else x0
    lines = [WindowLine(w, best_x[2 * j], best_x[2 * j + 1]) for j, w in enumerate(windows)]
    return solve_backward(K, r, nu, T, div, S0, lines, n_gauss=n_gauss, n_hermite=n_hermite)


def optimize_last_window_only(
    K: float, r: float, nu: float, T: float, div: DividendSchedule, S0: float,
    *, n_gauss: int = 64, n_hermite: int = 20, max_std: float = 3.0,
    maxiter: int | None = None,
) -> LineRuleSolution:
    """The "last only" comparison rule (Section 11): a single straight line on
    the final exercise window alone, with no exercise permitted in any
    earlier window or dead zone. Passing ``solve_backward`` a one-element
    ``lines`` list for the last window reproduces exactly this: S0 is then
    carried to the last window's start purely by the Gaussian average used
    between windows, with no exercise windows or payoffs before it."""
    windows = exercise_windows(K, r, T, div)
    last = windows[-1]
    k_a = discounted_strike(last.a, K, r, div)
    k_e = discounted_strike(last.e, K, r, div)
    std_full = np.sqrt(max(variance(last.e, r, nu) - variance(last.a, r, nu), 1e-12))
    x0 = np.array([k_a - 0.15 * std_full, k_e - 0.15 * std_full])

    def objective(params: np.ndarray) -> float:
        L_a, L_T = params
        penalty = max(L_a - k_a, 0.0) ** 2 + max(L_T - k_e, 0.0) ** 2
        penalty += max(abs(L_T - L_a) - max_std * std_full, 0.0) ** 2
        line = WindowLine(last, L_a, L_T)
        try:
            sol = solve_backward(K, r, nu, T, div, S0, [line], n_gauss=n_gauss, n_hermite=n_hermite)
            value = sol.lower_bound
        except Exception:
            value = -1e12
        return -(value - 1e3 * penalty)

    maxiter_eff = 400 * len(x0) if maxiter is None else maxiter
    result = minimize(objective, x0, method="Nelder-Mead",
                       options={"xatol": 1e-4, "fatol": 1e-7, "maxiter": maxiter_eff, "adaptive": True})
    line = WindowLine(last, result.x[0], result.x[1])
    return solve_backward(K, r, nu, T, div, S0, [line], n_gauss=n_gauss, n_hermite=n_hermite)


def _fresh_window_value(
    t: float, y: float, window: Window, continuation: Callable[[np.ndarray], np.ndarray],
    K: float, r: float, nu: float, T: float, div: DividendSchedule, *,
    max_std: float = 3.0, n_gauss: int = 32, maxiter: int = 80,
) -> float:
    """Best value reachable from (t, y) by "a fresh line over the rest of the
    window" (paper Section 8): optimise a brand-new straight line on the
    sub-window [t, window.e], feeding into the fixed ``continuation`` used by
    the already-solved later windows, and return its value at (t, y). This is
    the challenger Theorem 12 certifies against, distinct from the globally
    optimised line of the window (using that one instead collapses to the
    weaker, already-rejected "same line" certificate)."""
    e = window.e
    k_t = discounted_strike(t, K, r, div)
    k_e = discounted_strike(e, K, r, div)
    std_full = np.sqrt(max(variance(e, r, nu) - variance(t, r, nu), 1e-12))
    sub_window = Window(t, e)
    max_rise = max_std * std_full

    # Paper safeguard (Section 8, numerical safeguards): lines must stay below
    # the strike and rise by at most three standard deviations of the
    # remaining window, else quadrature can overstate a steep line's value.
    # Hard box bounds (rather than a soft penalty) enforce this exactly, so
    # the optimiser can never "cheat" by exploring an inadmissible line.
    L_t_lo = y - max_rise
    L_t_hi = min(y, k_t)
    if L_t_hi <= L_t_lo:
        L_t_hi = L_t_lo + 1e-6

    def objective(params: np.ndarray) -> float:
        L_t, delta = params
        L_e = L_t + delta
        line = WindowLine(sub_window, L_t, L_e)
        val = float(window_value(t, y, line, K, r, nu, T, div, continuation, n_gauss=n_gauss))
        return -val

    bounds = [(L_t_lo, L_t_hi), (-max_rise, max_rise)]
    x0 = np.array([min(max(y - 0.15 * std_full, L_t_lo), L_t_hi), np.clip(k_e - y, -max_rise, max_rise)])
    result = minimize(objective, x0, method="L-BFGS-B", bounds=bounds,
                       options={"maxiter": maxiter, "eps": 1e-4})
    return -result.fun


def certified_upper_bound(
    sol: LineRuleSolution, x: float, *, threshold: float = 2e-5, n_grid: int = 40,
    n_gauss_pi: int = 96, bisection_tol: float = 1e-3, n_gauss_challenger: int = 32,
) -> tuple[float, Callable[[np.ndarray], np.ndarray]]:
    """Theorem 12: at each node, certify continuation with "a fresh line over
    the rest of the window, followed by the fixed later lines" (Section 8),
    i.e. a freshly re-optimised sub-window line feeding into the same
    ``continuations[j]`` used by the global solve; using the globally
    optimised line itself as its own challenger understates the true
    continuation value and inflates the resulting bound. Then U^L = Pi(c^L)."""
    K, r, nu, T, div = sol.K, sol.r, sol.nu, sol.T, sol.div
    boundary_nodes: list[float] = []
    boundary_values: list[float] = []
    for line, continuation in zip(sol.lines, sol.continuations):
        a, e = line.window.a, line.window.e
        ts = np.linspace(a, min(e, a + 0.999999 * (e - a)), n_grid)
        for t in ts:
            beta = line.slope(r, nu)
            v_a, v_t = variance(a, r, nu), variance(t, r, nu)
            L_t = line.L_a + beta * (v_t - v_a)
            k_t = discounted_strike(t, K, r, div)

            def excess(y: float, _t=t, _k_t=k_t) -> float:
                challenger = _fresh_window_value(_t, y, line.window, continuation, K, r, nu, T, div,
                                                  n_gauss=n_gauss_challenger)
                return challenger - (_k_t - y)

            lo, hi = L_t, k_t
            if excess(lo + bisection_tol) > threshold:
                y_star = lo
            elif excess(hi - bisection_tol) <= threshold:
                y_star = hi
            else:
                y_star = brentq(lambda y: excess(y) - threshold, lo + bisection_tol, hi - bisection_tol,
                                 xtol=bisection_tol)
            boundary_nodes.append(t)
            boundary_values.append(y_star)

    nodes_arr = np.array(boundary_nodes)
    values_arr = np.array(boundary_values)

    def c_L(u: np.ndarray) -> np.ndarray:
        return np.interp(u, nodes_arr, values_arr)

    upper = pi_of_boundary(c_L, K, r, nu, T, div, x, n_gauss=n_gauss_pi)
    return upper, c_L
