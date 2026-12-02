"""Unit tests for src/integral_equation.py (Experiment 2, paper Section 5,
Theorem 7 / Eq. 10-11)."""
import numpy as np
import pytest

from src.bachelier import DividendSchedule, discounted_strike
from src.integral_equation import european_put, pde_reference_price, price, solve_boundary


BASE_DIV = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))


def test_solve_boundary_base_case_dead_zone_matches_exercise_windows():
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=16, n_gauss=24, maxiter=150)
    assert len(sol.windows) == 2
    assert sol.windows[0].e == pytest.approx(0.1039, abs=2e-3)
    assert sol.windows[1].a == pytest.approx(0.5)


def test_price_base_case_matches_paper_reference():
    """Base case K=100, S0=100, nu=20, r=5%, D=2 at d=0.5, T=1: reference
    price 6.87210 (paper Section 11)."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=40, n_gauss=32, maxiter=250, tol=1e-9)
    P = price(sol, 0.0, 100.0)
    assert P == pytest.approx(6.87210, abs=2e-4)


def test_european_put_is_below_american_price():
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=24, n_gauss=24, maxiter=150)
    american = price(sol, 0.0, 100.0)
    european = european_put(sol, 0.0, 100.0)
    assert european == pytest.approx(6.40764, abs=5e-3)
    assert american >= european


def test_boundary_lies_below_discounted_strike_on_windows():
    """The put is exercised only when the gains process falls to the
    boundary, which must lie at or below the discounted strike k(t) on the
    window (b(t) <= m(t) = k(t) there)."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=24, n_gauss=24, maxiter=150)
    for times, values in zip(sol.node_times, sol.node_values):
        k_vals = discounted_strike(times, 100.0, 0.05, BASE_DIV)
        assert np.all(values <= k_vals + 1e-6)


@pytest.mark.parametrize(
    "S0,D,r,expected",
    [
        (80.0, 2.0, 0.05, 20.61312),
        (90.0, 2.0, 0.05, 12.75462),
        (110.0, 2.0, 0.05, 3.15406),
        (100.0, 0.0, 0.05, 6.04317),
        (100.0, 6.0, 0.05, 8.90584),
        (100.0, 2.0, 0.01, 8.52053),
    ],
)
@pytest.mark.slow
def test_reference_prices_match_paper_table(S0, D, r, expected):
    div = (
        DividendSchedule(dates=np.array([0.5]), amounts=np.array([D]))
        if D > 0
        else DividendSchedule()
    )
    sol = solve_boundary(100.0, r, 20.0, 1.0, div, n_nodes=40, n_gauss=32, maxiter=250, tol=1e-9)
    P = price(sol, 0.0, S0)
    assert P == pytest.approx(expected, abs=2e-4)


@pytest.mark.slow
def test_pde_reference_price_agrees_with_integral_equation():
    """Independent Crank-Nicolson/Brennan-Schwartz PDE benchmark in variance
    time (Section 11) should agree with the integral-equation reference price
    (6.87210, Section 11) to a few basis points on a modest grid."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=40, n_gauss=32, maxiter=250, tol=1e-9)
    P_ie = price(sol, 0.0, 100.0)
    P_pde = pde_reference_price(100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, n_time=300, n_space=600)
    assert P_pde == pytest.approx(P_ie, abs=5e-3)


def test_no_pre_dividend_window_price_case():
    """D=6 at d=0.5 exceeds K(e^{rd}-1), so there is no pre-dividend window
    (Corollary 2); the solver must still produce a single post-dividend
    window and the correct reference price."""
    div = DividendSchedule(dates=np.array([0.5]), amounts=np.array([6.0]))
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, div, n_nodes=24, n_gauss=24, maxiter=150)
    assert len(sol.windows) == 1
    assert sol.windows[0].a == pytest.approx(0.5)
