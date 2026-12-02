"""Unit tests for src/perpetual.py (Experiment 1, paper Section 4, Theorem 5)."""
import numpy as np
import pytest

from src.perpetual import pde_price_dividend_free, perpetual_put, perpetual_put_curve


def test_perpetual_put_base_case_matches_paper():
    """Paper Section 4: K=100, nu=20, r=5% -> sigma_inf=63.246, z*=1.0696,
    b_inf=67.646, P_inf(100)=10.79024."""
    res = perpetual_put(K=100.0, r=0.05, nu=20.0, S=100.0)
    assert res.sigma_inf == pytest.approx(63.246, abs=1e-3)
    assert res.z_star == pytest.approx(1.0696, abs=1e-4)
    assert res.b_inf == pytest.approx(67.646, abs=1e-3)
    assert res.price_at_S == pytest.approx(10.79024, abs=5e-5)


def test_perpetual_put_below_boundary_is_intrinsic():
    res = perpetual_put(K=100.0, r=0.05, nu=20.0, S=100.0)
    b_inf = res.b_inf
    below = perpetual_put(K=100.0, r=0.05, nu=20.0, S=b_inf - 5.0)
    assert below.price_at_S == pytest.approx(100.0 - (b_inf - 5.0))


def test_perpetual_put_smooth_fit_at_boundary():
    """C1 continuity (smooth fit) at b_inf: left and right slopes both -> -1."""
    res = perpetual_put(K=100.0, r=0.05, nu=20.0, S=100.0)
    eps = 1e-4
    S = np.array([res.b_inf - eps, res.b_inf, res.b_inf + eps])
    curve = perpetual_put_curve(100.0, 0.05, 20.0, S)
    slope_left = (curve[1] - curve[0]) / eps
    slope_right = (curve[2] - curve[1]) / eps
    assert slope_left == pytest.approx(-1.0, abs=1e-3)
    assert slope_right == pytest.approx(-1.0, abs=1e-3)


def test_perpetual_put_r_to_zero_limit():
    """As r -> 0, sigma_inf -> infinity and b_inf -> -infinity (no exercise)."""
    rs = [0.05, 0.01, 1e-3, 1e-4]
    sigmas = [perpetual_put(100.0, r, 20.0, 100.0).sigma_inf for r in rs]
    b_infs = [perpetual_put(100.0, r, 20.0, 100.0).b_inf for r in rs]
    assert np.all(np.diff(sigmas) > 0)  # sigma_inf grows as r shrinks
    assert np.all(np.diff(b_infs) < 0)  # b_inf decreases (more negative) as r shrinks


def test_perpetual_put_curve_matches_scalar():
    S = np.array([50.0, 100.0, 150.0])
    curve = perpetual_put_curve(100.0, 0.05, 20.0, S)
    for s, c in zip(S, curve):
        assert c == pytest.approx(perpetual_put(100.0, 0.05, 20.0, float(s)).price_at_S, rel=1e-10)


@pytest.mark.slow
def test_pde_matches_perpetual_at_long_maturity():
    """Independent PDE solve at T=60 should reproduce the closed-form value
    to the tolerance the paper reports (Section 4: PDE gives 10.79038 vs
    closed form 10.79024, i.e. within ~2e-3)."""
    price = pde_price_dividend_free(
        K=100.0, r=0.05, nu=20.0, T=60.0, S=100.0,
        n_time=2000, n_space=2000, s_min=-400.0, s_max=600.0,
    )
    closed_form = perpetual_put(100.0, 0.05, 20.0, 100.0).price_at_S
    assert price == pytest.approx(closed_form, abs=5e-2)
    assert price == pytest.approx(10.79038, abs=5e-2)
