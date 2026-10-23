import numpy as np
import pytest
from scipy.special import gammaincc
from scipy.stats import ncx2

from vollab import bs, sabr_pde
from vollab.sabr import SABR

CASES = [
    (SABR(0.2, 1.0, -0.5, 0.3), 100.0, 1.0),
    (SABR(2.0, 0.5, -0.3, 0.4), 100.0, 1.0),
    (SABR(0.026, 0.5, -0.1, 0.4), 0.0488, 10.0),
    (SABR(0.0873, 0.7, -0.48, 0.47), 0.0325, 10.0),
    (SABR(0.01, 0.0, 0.3, 0.6), 0.03, 5.0),
]


def cev_call(F, K, T, sigma, beta):
    c = 1.0 - beta
    v = c * c * sigma * sigma * T
    a, x = K ** (2 * c) / v, F ** (2 * c) / v
    return F * ncx2.sf(a, 1 / c + 2, x) - K * ncx2.cdf(x, 1 / c, a)


@pytest.mark.parametrize("p, f, T", CASES)
def test_mass_and_forward_are_conserved(p, f, T):
    d = sabr_pde.solve(p, f, T)
    assert d.mass == pytest.approx(1.0, abs=1e-12)
    assert d.forward == pytest.approx(f, rel=1e-12)
    assert d.m.min() >= 0.0


@pytest.mark.parametrize("p, f, T", CASES)
def test_prices_are_arbitrage_free(p, f, T):
    d = sabr_pde.solve(p, f, T)
    K = np.linspace(0.0, 3.0 * f, 301)
    c = d.call(K)
    assert np.all(np.diff(c) <= 0.0)
    assert np.all(np.diff(c, 2) >= -1e-15 * f)
    np.testing.assert_allclose(c - d.put(K), f - K, atol=1e-13 * f)


def test_cev_limit_converges_at_second_order():
    f, T, beta = 0.05, 2.0, 0.5
    sigma = 0.2 * f**0.5
    K = f * np.array([0.3, 0.6, 0.8, 1.0, 1.25, 1.6, 2.5])
    exact = cev_call(f, K, T, sigma, beta)
    err = [
        np.abs(sabr_pde.solve(SABR(sigma, beta, 0.0, 0.0), f, T, n, n // 4).call(K) - exact).max()
        for n in (200, 400, 800)
    ]
    assert err[-1] < 3e-6 * f
    assert err[0] / err[1] > 3.5 and err[1] / err[2] > 3.5


def test_absorbed_mass_matches_cev():
    f, T, beta = 0.05, 8.0, 0.5
    sigma = 0.4 * f**0.5
    d = sabr_pde.solve(SABR(sigma, beta, 0.0, 0.0), f, T, 800, 200)
    assert d.F[0] == 0.0
    c = 1 - beta
    x = f ** (2 * c) / (c * c * sigma * sigma * T)
    assert d.m[0] == pytest.approx(gammaincc(0.5 / c, 0.5 * x), abs=2e-6)


def test_lognormal_limit_is_black_scholes():
    d = sabr_pde.solve(SABR(0.3, 1.0, 0.0, 0.0), 100.0, 2.0, 800, 200)
    assert d.F[0] == pytest.approx(100.0 * np.exp(-5.0 * 0.3 * np.sqrt(2.0)))
    K = np.array([40.0, 70.0, 100.0, 140.0, 250.0])
    np.testing.assert_allclose(d.vol(K), 0.3, atol=2e-5)
    np.testing.assert_allclose(d.call(K), bs.price(100.0, K, 2.0, 0.0, 0.3), atol=5e-4)


@pytest.mark.parametrize("p", [SABR(0.2, 1.0, -0.5, 0.3), SABR(2.0, 0.5, -0.3, 0.4)])
def test_close_to_hagan_near_the_money(p):
    f, T = 100.0, 0.5
    K = f * np.exp(0.2 * np.sqrt(T) * np.array([-1.0, -0.5, 0.0, 0.5, 1.0]))
    err = 1e4 * (sabr_pde.solve(p, f, T, 800, 100).vol(K) - p.vol(f, K, T))
    assert abs(err[2]) < 0.5
    assert np.abs(err).max() < 2.0


def test_below_hagan_where_hagan_density_is_negative():
    p, f, T = SABR(0.026, 0.5, -0.1, 0.4), 0.0488, 10.0
    d = sabr_pde.solve(p, f, T)
    low = f * np.array([0.1, 0.2, 0.3])
    assert p.density(f, low, T).min() < 0.0
    assert np.all(d.vol(low) < p.vol(f, low, T) - 0.01)
    assert d.q.min() >= 0.0


@pytest.mark.parametrize("rho", [-0.99, -0.3, 0.0, 0.7, 0.99])
@pytest.mark.parametrize("nu", [0.0, 0.4, 3.0])
def test_y_and_z_round_trip(rho, nu):
    p = SABR(0.03, 0.5, rho, nu)
    y = np.linspace(-6.0, 6.0, 49)
    np.testing.assert_allclose(sabr_pde.y_of_z(sabr_pde.z_of_y(y, p), p), y, atol=1e-9)


def test_y_has_unit_local_vol():
    p = SABR(0.03, 0.5, -0.6, 0.8)
    a, r, n = p.alpha, p.rho, p.nu
    z = np.linspace(-0.2, 0.5, 15)
    h = 1e-7
    slope = (sabr_pde.y_of_z(z + h, p) - sabr_pde.y_of_z(z - h, p)) / (2 * h)
    np.testing.assert_allclose(slope, 1 / np.sqrt(a * a + 2 * a * r * n * z + n * n * z * z))


def test_gamma_is_continuous_at_the_forward():
    f, beta = 0.04, 0.6
    F = f * (1 + np.array([-1e-6, -1e-13, 0.0, 1e-13, 1e-6]))
    g = sabr_pde.gamma(F, f, beta)
    np.testing.assert_allclose(g, beta * f ** (beta - 1), rtol=1e-5)
