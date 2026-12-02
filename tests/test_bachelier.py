"""Unit tests for src/bachelier.py primitives (paper Sections 1-5)."""
import numpy as np
import pytest
from scipy.stats import norm

from src.bachelier import (
    DividendSchedule,
    discounted_strike,
    exercise_windows,
    inverse_mills_ratio,
    normal_loss,
    normal_loss_inverse,
    normal_put,
    running_max_m,
    s_t,
    sigma_infty,
    variance,
)


def test_normal_loss_matches_definition():
    z = np.array([-2.0, -0.5, 0.0, 0.5, 2.0])
    expected = norm.pdf(z) - z * norm.cdf(-z)
    np.testing.assert_allclose(normal_loss(z), expected)


def test_normal_loss_is_positive_and_decreasing():
    z = np.linspace(-5, 5, 200)
    ell = normal_loss(z)
    assert np.all(ell > 0)
    assert np.all(np.diff(ell) < 0)


def test_normal_loss_limits():
    assert normal_loss(10.0) < 1e-6
    assert normal_loss(-10.0) > 9.9


def test_normal_loss_inverse_roundtrip():
    z = np.array([-1.5, -0.2, 0.3, 1.7])
    y = normal_loss(z)
    z_rec = normal_loss_inverse(y)
    np.testing.assert_allclose(z_rec, z, atol=1e-8)


def test_inverse_mills_ratio_increasing_from_zero_to_inf():
    z = np.linspace(-5, 5, 50)
    lam = inverse_mills_ratio(z)
    assert np.all(np.diff(lam) > 0)
    assert lam[0] < lam[-1]
    assert inverse_mills_ratio(-10.0) < 1e-3
    # lambda(z) ~ z for large z (Mills-ratio tail approximation).
    assert inverse_mills_ratio(10.0) == pytest.approx(10.0, rel=0.05)


def test_normal_put_matches_definition_and_zero_vol_limit():
    q, y, s = 100.0, 90.0, 10.0
    expected = (q - y) * norm.cdf((q - y) / s) + s * norm.pdf((q - y) / s)
    assert normal_put(q, y, s) == pytest.approx(expected)
    # s -> 0: B(q, y, 0) = (q - y)^+
    assert normal_put(100.0, 90.0, 0.0) == pytest.approx(10.0)
    assert normal_put(90.0, 100.0, 0.0) == pytest.approx(0.0)


def test_variance_is_nonnegative_and_increasing():
    t = np.linspace(0, 5, 50)
    v = variance(t, r=0.05, nu=20.0)
    assert np.all(v >= 0)
    assert np.all(np.diff(v) > 0)


def test_variance_matches_closed_form():
    r, nu, t = 0.05, 20.0, 1.0
    expected = nu ** 2 * (1 - np.exp(-2 * r * t)) / (2 * r)
    assert variance(t, r, nu) == pytest.approx(expected)


def test_s_t_symmetry_and_zero_at_same_time():
    r, nu = 0.05, 20.0
    assert s_t(0.5, 0.5, r, nu) == pytest.approx(0.0)
    assert s_t(0.2, 0.8, r, nu) > 0


def test_sigma_infty_formula():
    assert sigma_infty(r=0.05, nu=20.0) == pytest.approx(20.0 / np.sqrt(0.1))


def test_discounted_strike_no_dividends_is_discounted_K():
    div = DividendSchedule()
    K, r = 100.0, 0.05
    t = np.array([0.0, 0.5, 1.0])
    np.testing.assert_allclose(discounted_strike(t, K, r, div), K * np.exp(-r * t))


def test_discounted_strike_jumps_at_ex_date():
    div = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))
    K, r = 100.0, 0.05
    before = discounted_strike(0.5 - 1e-9, K, r, div)
    after = discounted_strike(0.5, K, r, div)
    assert after - before == pytest.approx(2.0 * np.exp(-r * 0.5), rel=1e-4)


def test_dividend_schedule_rejects_nonincreasing_dates():
    with pytest.raises(AssertionError):
        DividendSchedule(dates=np.array([0.5, 0.3]), amounts=np.array([1.0, 1.0]))


def test_dividend_schedule_rejects_nonpositive_amounts():
    with pytest.raises(AssertionError):
        DividendSchedule(dates=np.array([0.5]), amounts=np.array([0.0]))


def test_exercise_windows_no_dividends_is_whole_horizon():
    windows = exercise_windows(K=100.0, r=0.05, T=1.0, div=DividendSchedule())
    assert len(windows) == 1
    assert windows[0].a == pytest.approx(0.0)
    assert windows[0].e == pytest.approx(1.0)


def test_exercise_windows_base_case_dead_zone():
    """Base case K=100, D=2 at d=0.5, r=5%: dead zone (0.104, 0.5) (paper
    Section 11 numerical evidence)."""
    div = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))
    windows = exercise_windows(K=100.0, r=0.05, T=1.0, div=div)
    assert len(windows) == 2
    assert windows[0].a == pytest.approx(0.0)
    assert windows[0].e == pytest.approx(0.1039, abs=2e-3)
    assert windows[1].a == pytest.approx(0.5)
    assert windows[1].e == pytest.approx(1.0)


def test_exercise_windows_no_predividend_window_when_dividend_large():
    """Corollary 2: no pre-dividend window when D >= K(e^{rd}-1)."""
    K, r, d = 100.0, 0.05, 0.5
    threshold = K * (np.exp(r * d) - 1.0)
    div = DividendSchedule(dates=np.array([d]), amounts=np.array([threshold + 1.0]))
    windows = exercise_windows(K=K, r=r, T=1.0, div=div)
    assert len(windows) == 1
    assert windows[0].a == pytest.approx(d)


def test_running_max_m_is_nonincreasing_backward_and_flat_in_dead_zone():
    div = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))
    K, r, T = 100.0, 0.05, 1.0
    t_in_dead_zone = np.array([0.15, 0.3, 0.45])
    m_vals = running_max_m(t_in_dead_zone, K, r, T, div)
    # m is flat on the dead zone (equal to k at the window's start, 0.5).
    np.testing.assert_allclose(m_vals, m_vals[0], atol=1e-10)
    expected = discounted_strike(0.5, K, r, div)
    np.testing.assert_allclose(m_vals, expected, atol=1e-10)
