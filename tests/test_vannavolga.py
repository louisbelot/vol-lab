import numpy as np
import pytest

from vollab import bs, heston
from vollab import vannavolga as vv
from vollab.heston import Heston

F, T = 100.0, 0.25
PILLARS = [94.0, 100.0, 104.0]
SPY = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
VOLS = list(heston.model_vols(SPY, F, PILLARS, T))
K = np.linspace(88.0, 108.0, 41)


def test_lagrange_basis():
    L = vv.lagrange(PILLARS, PILLARS)
    np.testing.assert_allclose(L, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(vv.lagrange(K, PILLARS).sum(axis=0), 1.0, atol=1e-12)


def test_pillars_are_repriced():
    np.testing.assert_allclose(vv.implied(F, PILLARS, T, PILLARS, VOLS), VOLS, atol=1e-12)
    np.testing.assert_allclose(vv.first_order(PILLARS, PILLARS, VOLS), VOLS, atol=1e-12)
    np.testing.assert_allclose(vv.second_order(F, PILLARS, T, PILLARS, VOLS), VOLS, atol=1e-12)


def test_flat_smile_is_black_scholes():
    flat = [0.2, 0.2, 0.2]
    np.testing.assert_allclose(vv.implied(F, K, T, PILLARS, flat), 0.2, atol=1e-12)
    np.testing.assert_allclose(vv.second_order(F, K, T, PILLARS, flat), 0.2, atol=1e-15)


def test_closed_form_weights_solve_the_vega_vanna_volga_system():
    sigma = VOLS[1]
    target = bs.greeks(F, K, T, 0.0, sigma)
    hedges = [bs.greeks(F, k, T, 0.0, sigma) for k in PILLARS]
    x = vv.hedge_ratios(target, hedges)
    np.testing.assert_allclose(x.T, vv.weights(F, K, T, PILLARS, sigma), rtol=1e-11, atol=1e-13)


def test_hedge_ratios_match_the_target_greeks():
    vols = np.array([0.25, 0.2, 0.17])
    target = bs.greeks(F, 97.0, T, 0.0, 0.21)
    hedges = [bs.greeks(F, k, 2 * T, 0.0, s) for k, s in zip(PILLARS, vols, strict=True)]
    x = vv.hedge_ratios(target, hedges)
    for name in ("vega", "vanna", "volga"):
        got = sum(xi * getattr(g, name) for xi, g in zip(x, hedges, strict=True))
        assert got == pytest.approx(getattr(target, name), rel=1e-12)


def test_put_call_parity():
    call = vv.price(F, K, T, PILLARS, VOLS, D=0.99)
    put = vv.price(F, K, T, PILLARS, VOLS, D=0.99, kind="put")
    np.testing.assert_allclose(call - put, 0.99 * (F - K), atol=1e-12)


def test_second_order_tracks_the_exact_smile():
    exact = vv.implied(F, K, T, PILLARS, VOLS)
    e1 = np.abs(vv.first_order(K, PILLARS, VOLS) - exact)
    e2 = np.abs(vv.second_order(F, K, T, PILLARS, VOLS) - exact)
    inside = (K >= PILLARS[0]) & (K <= PILLARS[2])
    assert e2[inside].max() < 1e-3
    assert e2.max() < 0.1 * e1.max()
