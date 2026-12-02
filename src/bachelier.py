"""Shared Bachelier-model primitives for the American put with cash dividends.

Implements the model-free and model-specific building blocks of Sections 1-5
of the paper (Model and assumptions; Exercise windows; The normal-moment
family; The perpetual put; Exact early-exercise premium), used by every
experiment module in this repository:

- the discounted gains process and discounted strike (Eq. 2),
- the normal put / normal loss function (Eq. 3) and its inverse,
- the variance function v(t) and conditional standard deviation s_t(u),
- the running-maximum / dead-zone decomposition of Theorem 1 and Corollary 2.

All public functions are plain NumPy / SciPy; no external optimisation
library implements the paper's explicit dead-zone or loss-function formulas,
so they are coded directly from the equations above.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm


# ---------------------------------------------------------------------------
# Normal-moment family (Section 3 / Eq. 3)
# ---------------------------------------------------------------------------

def normal_loss(z: np.ndarray | float) -> np.ndarray | float:
    """Normal loss function ell(z) = phi(z) - z*Phi(-z) = E[(Z-z)^+] (paper Eq. 3)."""
    z = np.asarray(z, dtype=float)
    return norm.pdf(z) - z * norm.cdf(-z)


def normal_loss_inverse(y: np.ndarray | float) -> np.ndarray | float:
    """Solve ell(z) = y for z, given y > 0. ell is positive, convex, strictly
    decreasing from +inf (z -> -inf) to 0 (z -> +inf), so the root is unique
    (paper Section 1, properties of ell)."""
    y = np.atleast_1d(np.asarray(y, dtype=float))
    out = np.empty_like(y)
    for i, yi in enumerate(y):
        if yi <= 0:
            out[i] = np.inf
            continue
        lo, hi = -10.0, 10.0
        while normal_loss(lo) < yi:
            lo -= 10.0
        while normal_loss(hi) > yi:
            hi += 10.0
        out[i] = brentq(lambda z: normal_loss(z) - yi, lo, hi, xtol=1e-12, rtol=1e-14)
    return out if out.size > 1 else float(out[0])


def inverse_mills_ratio(z: np.ndarray | float) -> np.ndarray | float:
    """lambda(z) = phi(z)/Phi(-z), the inverse Mills ratio / normal hazard rate
    (paper Section 4). Strictly increasing from 0 to +inf."""
    z = np.asarray(z, dtype=float)
    return norm.pdf(z) / norm.cdf(-z)


def normal_put(q: np.ndarray | float, y: np.ndarray | float, s: np.ndarray | float) -> np.ndarray | float:
    """B(q, y, s) = E[(q - y - s Z)^+] = (q-y)*Phi((q-y)/s) + s*phi((q-y)/s)
    (paper Eq. 3), with the s -> 0 limit (q - y)^+ handled explicitly."""
    q = np.asarray(q, dtype=float)
    y = np.asarray(y, dtype=float)
    s = np.asarray(s, dtype=float)
    diff = q - y
    safe_s = np.where(s > 0, s, 1.0)
    z = diff / safe_s
    value = diff * norm.cdf(z) + s * norm.pdf(z)
    return np.where(s > 0, value, np.maximum(diff, 0.0))


# ---------------------------------------------------------------------------
# Variance function and conditional standard deviation (Section 1, Eq. 2)
# ---------------------------------------------------------------------------

def variance(t: np.ndarray | float, r: float, nu: float) -> np.ndarray | float:
    """v(t) = nu^2 (1 - exp(-2 r t)) / (2 r), the variance of X_t (paper Eq. 2)."""
    t = np.asarray(t, dtype=float)
    return nu ** 2 * (1.0 - np.exp(-2.0 * r * t)) / (2.0 * r)


def s_t(t: np.ndarray | float, u: np.ndarray | float, r: float, nu: float) -> np.ndarray | float:
    """s_t(u) = sqrt(v(u) - v(t)), conditional standard deviation of X_u given F_t
    (paper, Section 5)."""
    return np.sqrt(np.maximum(variance(u, r, nu) - variance(t, r, nu), 0.0))


def sigma_infty(r: float, nu: float) -> float:
    """sigma_infty = nu / sqrt(2r), the limiting standard deviation used by the
    perpetual put (paper Section 4)."""
    return nu / np.sqrt(2.0 * r)


def variance_inverse(v: np.ndarray | float, r: float, nu: float) -> np.ndarray | float:
    """Invert v(t) = nu^2 (1 - e^{-2rt}) / (2r) for t (paper Eq. 2), used to move
    between calendar time and variance time (Sections 7-9)."""
    v = np.asarray(v, dtype=float)
    ratio = np.clip(1.0 - 2.0 * r * v / nu ** 2, 1e-15, None)
    return -np.log(ratio) / (2.0 * r)


# ---------------------------------------------------------------------------
# Discounted strike, running maximum, exercise windows and dead zones
# (Section 2, Theorem 1 and Corollary 2)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class DividendSchedule:
    """A cash-dividend schedule (A2): dates strictly increasing in (0, T)."""

    dates: np.ndarray = field(default_factory=lambda: np.array([]))
    amounts: np.ndarray = field(default_factory=lambda: np.array([]))

    def __post_init__(self) -> None:
        dates = np.asarray(self.dates, dtype=float)
        amounts = np.asarray(self.amounts, dtype=float)
        assert dates.shape == amounts.shape
        assert np.all(np.diff(dates) > 0), "dividend dates must be strictly increasing"
        assert np.all(amounts > 0), "dividend amounts must be positive (A2)"
        object.__setattr__(self, "dates", dates)
        object.__setattr__(self, "amounts", amounts)

    @property
    def n(self) -> int:
        return len(self.dates)

    def cumulative_at(self, t: float) -> float:
        """C(t) = sum_{d_i <= t} D_i e^{-r d_i} is not stored here (it needs r);
        use discounted_strike below."""
        raise NotImplementedError


def discounted_strike(t: np.ndarray | float, K: float, r: float, div: DividendSchedule,
                       *, include_at_t: bool = True) -> np.ndarray | float:
    """k(t) = K e^{-rt} + sum_{d_i <= t} D_i e^{-r d_i} (paper Eq. 2).

    When ``include_at_t`` is False, dividends exactly at t are excluded (the
    pre-dividend strike just before an ex-date)."""
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    out = K * np.exp(-r * t_arr)
    if div.n:
        for d_i, D_i in zip(div.dates, div.amounts):
            mask = (t_arr >= d_i) if include_at_t else (t_arr > d_i)
            out = out + np.where(mask, D_i * np.exp(-r * d_i), 0.0)
    return out if np.ndim(t) else float(out[0])


@dataclass(frozen=True)
class Window:
    a: float  # window start (exercise is admissible in [a, e])
    e: float  # window end


def exercise_windows(K: float, r: float, T: float, div: DividendSchedule) -> list[Window]:
    """Exercise windows W and dead zones from Theorem 1 / Corollary 2.

    Returns a list of windows [a_j, e_j], sorted by time, with e_J = T. Dead
    zones are the complementary intervals. Implements the recursion
    M_i = max(k(d_i), M_{i+1}), with the dead zone on [d_{i-1}, d_i) being
    {t : K e^{-rt} + C_{i-1} < M_i} (Corollary 2), generalised to the case
    where a later dividend dominates (M_i > k(d_i))."""
    n = div.n
    if n == 0:
        return [Window(0.0, T)]

    boundaries = [0.0, *div.dates.tolist(), T]
    C = np.concatenate([[0.0], np.cumsum(div.amounts * np.exp(-r * div.dates))])

    # M_i = m(d_i) for i = 1..n, computed backward; the virtual last segment
    # [d_n, T] is dividend-free and strictly decreasing, so it never creates a
    # dead zone and does not constrain M_n from above.
    k_at_div = K * np.exp(-r * div.dates) + C[1:]  # k(d_i), post-dividend value
    M = np.empty(n)
    M[-1] = k_at_div[-1]
    for i in range(n - 2, -1, -1):
        M[i] = max(k_at_div[i], M[i + 1])

    windows: list[Window] = []
    dead_zones: list[tuple[float, float]] = []
    for i in range(n):  # interval [d_{i-1}, d_i), i = 1..n (0-indexed i)
        lo, hi = boundaries[i], boundaries[i + 1]
        C_prev = C[i]
        M_i = M[i]
        # Solve K e^{-rt} + C_prev = M_i for t*.
        rhs = (M_i - C_prev) / K
        if rhs <= 0:
            t_star = -np.inf  # the dead-zone condition never binds here
        else:
            t_star = -np.log(rhs) / r
        t_star = min(max(t_star, lo), hi)
        if t_star > lo:
            windows.append(Window(lo, t_star))
        if t_star < hi:
            dead_zones.append((t_star, hi))
    # Final dividend-free segment [d_n, T] is always a window.
    windows.append(Window(boundaries[-2], boundaries[-1]))

    # Merge adjacent windows that touch (can happen for very small dividends
    # where the dead zone collapses to a point).
    merged: list[Window] = []
    for w in windows:
        if merged and np.isclose(merged[-1].e, w.a):
            merged[-1] = Window(merged[-1].a, w.e)
        else:
            merged.append(w)
    return merged


def running_max_m(t: np.ndarray | float, K: float, r: float, T: float, div: DividendSchedule) -> np.ndarray | float:
    """m(t) = sup_{t <= s <= T} k(s) (paper Section 2), computed directly from
    the dead-zone/window decomposition: m is k(t) on windows and flat
    (equal to the value at the window's right end) on dead zones."""
    windows = exercise_windows(K, r, T, div)
    t_arr = np.atleast_1d(np.asarray(t, dtype=float))
    out = np.empty_like(t_arr)
    for idx, ti in enumerate(t_arr):
        # find the window (or dead zone) containing ti
        in_window = False
        for w in windows:
            if w.a - 1e-12 <= ti <= w.e + 1e-12:
                out[idx] = discounted_strike(ti, K, r, div)
                in_window = True
                break
        if not in_window:
            # ti is in a dead zone: m is flat, equal to k at the next window's start
            next_a = min((w.a for w in windows if w.a >= ti - 1e-12), default=T)
            out[idx] = discounted_strike(next_a, K, r, div)
    return out if np.ndim(t) else float(out[0])
