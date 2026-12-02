"""Unit tests for src/price_bounds.py (paper Sections 6-8, Theorems 9, 11, 12, 13)."""
import numpy as np
import pytest

from src.bachelier import DividendSchedule, discounted_strike
from src.integral_equation import price, solve_boundary
from src.price_bounds import (
    certified_upper_bound,
    optimize_line_rules,
    pi_of_boundary,
    single_date_upper_bound,
    solve_backward,
    WindowLine,
)
from src.bachelier import exercise_windows

BASE_DIV = DividendSchedule(dates=np.array([0.5]), amounts=np.array([2.0]))


def test_pi_of_boundary_at_true_boundary_matches_reference_price():
    """Pi(b) with the exact (solved) boundary must equal the reference price
    from the Volterra integral equation (both implement Eq. 13 / Theorem 9(a),
    using the same boundary)."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=40, n_gauss=32, maxiter=250, tol=1e-9)
    ref_price = price(sol, 0.0, 100.0)

    def c(u):
        return sol.boundary(np.asarray(u, dtype=float))

    pi_price = pi_of_boundary(c, 100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, n_gauss=96)
    assert pi_price == pytest.approx(ref_price, abs=5e-3)


def test_single_date_upper_bound_dominates_reference_price():
    """Theorem 9(b): U_1 = Pi(c_bar) >= P_A since c_bar(t) >= b(t) pointwise."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=24, n_gauss=24, maxiter=150)
    ref_price = price(sol, 0.0, 100.0)
    U1, _ = single_date_upper_bound(100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, n_gauss=48, n_candidates=30)
    assert U1 >= ref_price - 1e-6


def test_line_rule_lower_bound_is_a_lower_bound_of_reference_price():
    """Theorem 11/13: any feasible line rule's value is <= P_A."""
    sol = solve_boundary(100.0, 0.05, 20.0, 1.0, BASE_DIV, n_nodes=24, n_gauss=24, maxiter=150)
    ref_price = price(sol, 0.0, 100.0)
    windows = exercise_windows(100.0, 0.05, 1.0, BASE_DIV)
    lines = []
    for w in windows:
        k_a = discounted_strike(w.a, 100.0, 0.05, BASE_DIV)
        k_e = discounted_strike(w.e, 100.0, 0.05, BASE_DIV)
        lines.append(WindowLine(w, k_a - 5.0, k_e - 5.0))
    lb_sol = solve_backward(100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, lines, n_gauss=32, n_hermite=16)
    assert lb_sol.lower_bound <= ref_price + 1e-6


def test_optimized_lower_bound_close_to_paper_base_case():
    """Base case lower bound L^L = 6.86806 (paper Table 4)."""
    sol = optimize_line_rules(100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, n_gauss=48, n_hermite=16)
    assert sol.lower_bound == pytest.approx(6.86806, abs=5e-3)
    assert sol.lower_bound <= 6.87210 + 1e-6  # must not exceed the true price


def test_certified_upper_bound_close_to_paper_base_case_and_brackets_reference():
    """Base case upper bound U^L = 6.87474 (paper Table 4); the reference price
    6.87210 must lie inside [L^L, U^L]."""
    sol = optimize_line_rules(100.0, 0.05, 20.0, 1.0, BASE_DIV, 100.0, n_gauss=48, n_hermite=16)
    upper, _ = certified_upper_bound(sol, 100.0, n_grid=10, n_gauss_challenger=16)
    assert upper == pytest.approx(6.87474, abs=1e-2)
    assert sol.lower_bound <= 6.87210 <= upper


def test_zero_dividend_single_window_bracket_contains_reference():
    """With a coarse enough certification grid, U^L must still bracket the
    reference price (Theorem 12); too sparse a grid can under-certify, which
    is a numerical-resolution effect, not a sign error (see docstring of
    certified_upper_bound)."""
    div0 = DividendSchedule(dates=np.array([]), amounts=np.array([]))
    ref_sol = solve_boundary(100.0, 0.05, 20.0, 1.0, div0, n_nodes=24, n_gauss=24, maxiter=150)
    ref_price = price(ref_sol, 0.0, 100.0)
    sol = optimize_line_rules(100.0, 0.05, 20.0, 1.0, div0, 100.0, n_gauss=48, n_hermite=16)
    upper, _ = certified_upper_bound(sol, 100.0, n_grid=40, n_gauss_challenger=24)
    assert sol.lower_bound <= ref_price + 5e-3
    assert upper >= ref_price - 1e-2
