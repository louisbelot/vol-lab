import numpy as np
import pytest

from vollab import bs, calib
from vollab import double_barrier as db
from vollab import vannavolga as vv
from vollab.heston import Heston

F, T = 100.0, 0.25
PILLARS = [94.0, 100.0, 104.0]
SPY = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
VOLS = list(calib.model_vols(SPY, F, PILLARS, T))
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


S0, R, Q = 100.0, 0.04, 0.01
SKEW = [0.24, 0.2, 0.18]


def vanilla(K):
    return lambda s, v: float(bs.price(s, K, T, R, v, Q))


def dko(K, L, U):
    return lambda s, v: db.price(s, K, L, U, T, R, v, Q)


def test_exposure_matches_closed_form_greeks():
    e = vv.exposure(vanilla(97.0), S0, 0.2)
    g = bs.greeks(S0, 97.0, T, R, 0.2, Q)
    assert e.vega == pytest.approx(float(g.vega), rel=1e-7)
    assert e.vanna == pytest.approx(float(g.vanna), rel=1e-6)
    assert e.volga == pytest.approx(float(g.volga), rel=1e-6)


@pytest.mark.parametrize("K", [90.0, 97.0, 103.0, 110.0])
def test_exotic_on_a_vanilla_is_the_closed_form(K):
    fwd = S0 * np.exp((R - Q) * T)
    ref = vv.price(fwd, K, T, PILLARS, SKEW, D=np.exp(-R * T))
    assert vv.exotic(vanilla(K), S0, T, R, Q, PILLARS, SKEW) == pytest.approx(float(ref), abs=1e-6)


def test_exotic_flat_smile_and_zero_survival_are_black_scholes():
    fn = dko(100.0, 88.0, 112.0)
    bs_price = fn(S0, 0.2)
    assert vv.exotic(fn, S0, T, R, Q, PILLARS, [0.2] * 3) == pytest.approx(bs_price, abs=1e-12)
    assert vv.exotic(fn, S0, T, R, Q, PILLARS, SKEW, survival=0.0) == bs_price


def test_exotic_far_barriers_is_the_vanilla_adjustment():
    got = vv.exotic(dko(97.0, 1.0, 1e4), S0, T, R, Q, PILLARS, SKEW)
    assert got == pytest.approx(vv.exotic(vanilla(97.0), S0, T, R, Q, PILLARS, SKEW), rel=1e-8)


def test_survival_scales_the_correction():
    fn = dko(100.0, 88.0, 112.0)
    full = vv.exotic(fn, S0, T, R, Q, PILLARS, SKEW) - fn(S0, 0.2)
    half = vv.exotic(fn, S0, T, R, Q, PILLARS, SKEW, survival=0.5) - fn(S0, 0.2)
    assert half == pytest.approx(0.5 * full, rel=1e-12)


def test_omega_prices_each_pillar_smile_cost():
    w = vv.omega(S0, T, R, Q, PILLARS, SKEW)
    for K, v in zip(PILLARS, SKEW, strict=True):
        g = bs.greeks(S0, K, T, R, 0.2, Q)
        cost = bs.price(S0, K, T, R, v, Q) - bs.price(S0, K, T, R, 0.2, Q)
        assert g.vega * w[0] + g.vanna * w[1] + g.volga * w[2] == pytest.approx(float(cost))


def test_omega_vanishes_on_a_flat_smile():
    np.testing.assert_allclose(vv.omega(S0, T, R, Q, PILLARS, [0.2] * 3), 0.0, atol=1e-14)


@pytest.mark.parametrize("fn", [dko(100.0, 88.0, 112.0), vanilla(97.0), dko(104.0, 80.0, 115.0)])
def test_parts_add_up_to_the_hedge_ratio_price(fn):
    p = vv.parts(fn, S0, T, R, Q, PILLARS, SKEW)
    full = vv.exotic(fn, S0, T, R, Q, PILLARS, SKEW)
    assert sum(p) == pytest.approx(full, abs=1e-9)
    assert p.bs == fn(S0, 0.2)


def test_attenuated_at_full_weight_drops_only_the_vega_term():
    fn = dko(100.0, 88.0, 112.0)
    p = vv.parts(fn, S0, T, R, Q, PILLARS, SKEW)
    got = vv.attenuated([p], 1.0, vv.MARKET_EXIT)[0]
    assert got == pytest.approx(sum(p) - p.vega, abs=1e-14)
    assert vv.attenuated([p], 0.0, vv.Weights(1.0, 0.0, 1.0))[0] == p.bs
    assert vv.attenuated([p], 0.0, vv.MARKET_SURVIVAL)[0] == pytest.approx(p.bs + 0.5 * p.volga)


def test_fit_weights_recovers_known_weights():
    rng = np.random.default_rng(3)
    p = [vv.Parts(*rng.normal(size=4)) for _ in range(30)]
    g = rng.uniform(0.2, 1.0, 30)
    true = vv.Weights(0.42, 0.17, 0.52)
    got = vv.fit_weights(p, g, vv.attenuated(p, g, true))
    np.testing.assert_allclose(got, true, atol=1e-12)
    tied = vv.fit_weights(p, g, vv.attenuated(p, g, vv.Weights(0.6, 0.0, 0.6)), tied=True)
    np.testing.assert_allclose(tied, (0.6, 0.0, 0.6), atol=1e-12)
