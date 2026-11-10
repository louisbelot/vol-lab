from dataclasses import astuple, replace
from functools import partial

import numpy as np
import pytest
import synthetic
from scipy.integrate import solve_ivp
from scipy.special import ndtr

from vollab import bs, calib, fourier, heston, localvol
from vollab.heston import Heston
from vollab.iv import implied_vol

FO = Heston(v0=0.0175, kappa=1.5768, theta=0.0398, xi=0.5751, rho=-0.5711)
MODELS = [
    FO,
    Heston(v0=0.04, kappa=2.0, theta=0.04, xi=0.3, rho=-0.7),
    Heston(v0=0.09, kappa=0.5, theta=0.04, xi=1.0, rho=0.3),
    Heston(v0=0.01, kappa=4.0, theta=0.06, xi=0.8, rho=-0.95),
]


@pytest.mark.parametrize("h", MODELS)
@pytest.mark.parametrize("T", [0.05, 1.0, 10.0])
def test_cf_is_a_martingale_density(h, T):
    np.testing.assert_allclose(h.cf(np.array([0.0, -1j]), T), [1.0, 1.0], atol=1e-13)


@pytest.mark.parametrize("h", MODELS)
@pytest.mark.parametrize("T", [0.05, 1.0, 10.0])
def test_cumulants_match_the_cf(h, T):
    def lp(u):
        return np.log(h.cf(np.array(u, dtype=complex), T))

    c1 = ((lp(1e-5) - lp(-1e-5)) / 2e-5j).real
    c2 = -((lp(1e-3) - 2 * lp(0.0) + lp(-1e-3)) / 1e-6).real
    got = h.cumulants(T)
    assert got[0] == pytest.approx(c1, rel=1e-6)
    assert got[1] == pytest.approx(c2, rel=1e-5)


def test_fang_oosterlee_reference_prices():
    assert FO.price(100.0, 100.0, 1.0)[0] == pytest.approx(5.785155450, abs=2e-8)
    assert FO.price(100.0, 100.0, 10.0)[0] == pytest.approx(22.318945791474590, abs=1e-8)


def test_nag_reference_price():
    r = 0.025
    F, D = 100.0 * np.exp(r), np.exp(-r)
    assert FO.price(F, 100.0, 1.0, D)[0] == pytest.approx(7.2743, abs=5e-5)


@pytest.mark.parametrize("h", MODELS)
@pytest.mark.parametrize("T", [0.1, 1.0, 5.0])
def test_cos_matches_lewis(h, T):
    K = np.linspace(60.0, 160.0, 11)
    lewis = fourier.lewis(partial(h.cf, T=T), 100.0, K)
    np.testing.assert_allclose(h.price(100.0, K, T), lewis, atol=2e-5)
    np.testing.assert_allclose(h.price(100.0, K, T, N=2048), lewis, atol=1e-9)


def test_default_terms_follow_the_interval_width():
    h, T = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9), 10.0
    K = np.array([70.0, 100.0, 140.0])
    lewis = fourier.lewis(partial(h.cf, T=T), 100.0, K)
    assert np.abs(h.price(100.0, K, T, N=512) - lewis).max() > 0.01
    np.testing.assert_allclose(h.price(100.0, K, T), lewis, atol=1e-8)


@pytest.mark.parametrize("h", [MODELS[0], MODELS[1], MODELS[3]])
@pytest.mark.parametrize("T", [0.1, 1.0, 5.0])
def test_carr_madan_matches_lewis(h, T):
    K = np.linspace(60.0, 160.0, 11)
    cf = partial(h.cf, T=T)
    np.testing.assert_allclose(
        fourier.carr_madan(cf, 100.0, K), fourier.lewis(cf, 100.0, K), atol=2e-6
    )


def test_small_vol_of_vol_tends_to_black_scholes():
    K = np.array([80.0, 100.0, 125.0])
    T = 2.0
    errs = []
    for xi in (0.04, 0.02, 0.01):
        h = Heston(v0=0.02, kappa=1.2, theta=0.05, xi=xi, rho=-0.6)
        vol = np.sqrt(h.integrated_variance(T) / T)
        errs.append(np.abs(h.price(100.0, K, T) - bs.price(100.0, K, T, 0.0, vol)).max())
    assert errs[2] < 0.05
    assert 1.8 < errs[0] / errs[1] < 2.2
    assert 1.8 < errs[1] / errs[2] < 2.2


def test_monte_carlo_agrees():
    h = MODELS[1]
    T, n_steps, n_paths = 1.0, 250, 100_000
    rng = np.random.default_rng(11)
    dt = T / n_steps
    x = np.zeros(n_paths)
    v = np.full(n_paths, h.v0)
    for _ in range(n_steps):
        z1 = rng.standard_normal(n_paths)
        z2 = h.rho * z1 + np.sqrt(1.0 - h.rho**2) * rng.standard_normal(n_paths)
        vp = np.maximum(v, 0.0)
        x += -0.5 * vp * dt + np.sqrt(vp * dt) * z2
        v += h.kappa * (h.theta - vp) * dt + h.xi * np.sqrt(vp * dt) * z1
    K = np.array([80.0, 100.0, 120.0])
    payoff = np.maximum(100.0 * np.exp(x)[:, None] - K, 0.0)
    mc, se = payoff.mean(axis=0), payoff.std(axis=0) / np.sqrt(n_paths)
    assert np.all(np.abs(h.price(100.0, K, T) - mc) < 4 * se)


def test_little_trap_is_continuous_where_the_original_jumps():
    h, T = FO, 10.0
    u = np.linspace(1e-3, 40.0, 40001)

    def original(u):
        u = np.asarray(u, dtype=complex)
        b = h.kappa - h.rho * h.xi * 1j * u
        d = np.sqrt(b * b + h.xi**2 * (1j * u + u * u))
        g = (b + d) / (b - d)
        e = np.exp(d * T)
        C = h.kappa * h.theta / h.xi**2 * ((b + d) * T - 2 * np.log((1 - g * e) / (1 - g)))
        D = (b + d) / h.xi**2 * (1 - e) / (1 - g * e)
        return np.exp(C + D * h.v0)

    assert np.abs(np.diff(h.cf(u, T))).max() < 1e-3
    assert np.abs(np.diff(original(u))).max() > 1.0


def test_model_vols_invert_heston_prices():
    h, T = MODELS[0], 0.5
    K = np.array([70.0, 90.0, 100.0, 110.0, 140.0])
    call = h.price(100.0, K, T, N=256)
    put = call - (100.0 - K)
    want = np.where(
        K >= 100.0,
        implied_vol(call, 100.0, K, T, 0.0, 0.0, "call"),
        implied_vol(put, 100.0, K, T, 0.0, 0.0, "put"),
    )
    np.testing.assert_allclose(calib.model_vols(h, 100.0, K, T), want, rtol=1e-10)


def heston_smiles(h, T=(0.1, 0.25, 0.5, 1.0, 2.0)):
    def w(k, t):
        return calib.model_vols(h, 100.0, 100.0 * np.exp(k), t) ** 2 * t

    return synthetic.smiles(w, T)


def test_calibration_recovers_parameters():
    truth = Heston(v0=0.03, kappa=2.5, theta=0.05, xi=0.9, rho=-0.7)
    got = heston.calibrate(heston_smiles(truth))
    np.testing.assert_allclose(astuple(got), astuple(truth), rtol=1e-4)


def test_calibration_ignores_quotes_outside_the_delta_band():
    truth = Heston(v0=0.03, kappa=2.5, theta=0.05, xi=0.9, rho=-0.7)
    smiles, n_bad = [], 0
    for s in heston_smiles(truth):
        sd = s.iv * np.sqrt(s.T)
        delta = ndtr(-s.k / sd + 0.5 * sd)
        tails = (delta < 0.05) | (delta > 0.95)
        n_bad += tails.sum()
        smiles.append(replace(s, iv=np.where(tails, 0.5 * s.iv, s.iv)))
    assert n_bad > 20
    got = heston.calibrate(smiles)
    np.testing.assert_allclose(astuple(got), astuple(truth), rtol=1e-4)


SPY = Heston(v0=0.0276, kappa=3.55, theta=0.0505, xi=1.48, rho=-0.67)
STATE_F = np.array([70.0, 85.0, 100.0, 100.0, 120.0, 140.0])
STATE_V = np.array([0.005, 0.01, 0.04, 0.2, 0.12, 0.35])


def at_state(h, F, v, K, T, kind):
    pairs = zip(F, v, strict=True)
    return np.array([replace(h, v0=b).price(a, K, T, kind=kind)[0] for a, b in pairs])


@pytest.mark.parametrize("h", [SPY, FO])
@pytest.mark.parametrize("T", [1 / 252, 0.1, 1.0])
@pytest.mark.parametrize("kind", ["call", "put"])
def test_state_greeks_price_every_state(h, T, kind):
    g = heston.state_greeks(h, STATE_F, STATE_V, 100.0, T, kind)
    np.testing.assert_allclose(g.price, at_state(h, STATE_F, STATE_V, 100.0, T, kind), atol=2e-6)


@pytest.mark.parametrize("T", [5 / 252, 0.25])
def test_state_greeks_match_finite_differences(T):
    K, dF, dv = 95.0, 1e-3 * STATE_F, 1e-4
    g = heston.state_greeks(SPY, STATE_F, STATE_V, K, T, "put")
    up = at_state(SPY, STATE_F + dF, STATE_V, K, T, "put")
    down = at_state(SPY, STATE_F - dF, STATE_V, K, T, "put")
    np.testing.assert_allclose(g.delta, (up - down) / (2 * dF), atol=2e-5)
    up = at_state(SPY, STATE_F, STATE_V + dv, K, T, "put")
    down = at_state(SPY, STATE_F, STATE_V - dv, K, T, "put")
    np.testing.assert_allclose(g.dv, (up - down) / (2 * dv), rtol=1e-4, atol=1e-3)


def test_state_greeks_put_call_parity():
    c = heston.state_greeks(SPY, STATE_F, STATE_V, 110.0, 0.5, "call", D=0.98)
    p = heston.state_greeks(SPY, STATE_F, STATE_V, 110.0, 0.5, "put", D=0.98)
    np.testing.assert_allclose(c.price - p.price, 0.98 * (STATE_F - 110.0), atol=1e-12)
    np.testing.assert_allclose(c.delta - p.delta, 0.98, atol=1e-12)
    np.testing.assert_allclose(c.dv, p.dv, atol=1e-12)


def test_state_greeks_dv_is_positive_and_largest_at_the_money():
    F = np.linspace(60.0, 160.0, 101)
    g = heston.state_greeks(SPY, F, 0.04, 100.0, 0.25)
    assert np.all(g.dv > 0)
    assert 90.0 < F[np.argmax(g.dv)] < 110.0


def riccati_cf(h, theta, knots, u, T):
    def rhs(tau, y):
        D = y[1]
        th = theta[min(np.searchsorted(knots, T - tau, side="right"), len(theta) - 1)]
        dD = -0.5 * (u * u + 1j * u) + (1j * u * h.rho * h.xi - h.kappa) * D
        return [h.kappa * th * D, dD + 0.5 * h.xi**2 * D * D]

    edges = sorted({0.0, T, *(T - k for k in knots if 0.0 < k < T)})
    y = np.zeros(2, dtype=complex)
    for a, b in zip(edges[:-1], edges[1:], strict=True):
        y = solve_ivp(rhs, (a, b), y, rtol=1e-12, atol=1e-14).y[:, -1]
    return np.exp(y[0] + y[1] * h.v0)


TERM = Heston(v0=0.04, kappa=1.5, theta=0.04, xi=0.9, rho=-0.7)


def test_term_flat_theta_is_heston():
    term = heston.HestonTerm.buckets(TERM, [0.04] * 4, 1.0)
    u = np.array([0.3, 1.0, 5.0, 20.0])
    np.testing.assert_allclose(term.cf(u, 1.0), TERM.cf(u, 1.0), rtol=1e-12, atol=1e-15)
    K = np.array([80.0, 100.0, 125.0])
    np.testing.assert_allclose(term.price(100.0, K, 1.0), TERM.price(100.0, K, 1.0), atol=1e-9)


@pytest.mark.parametrize("u", [0.5, 2.0, 7.0])
def test_term_cf_solves_the_riccati_system(u):
    theta, knots = (0.02, 0.08, 0.05), (0.25, 0.6, 1.0)
    term = heston.HestonTerm(TERM.v0, TERM.kappa, TERM.xi, TERM.rho, theta, knots)
    for T in (0.4, 1.0, 1.7):
        assert abs(term.cf(u, T) - riccati_cf(TERM, theta, knots, u, T)) < 1e-9


def test_term_is_a_martingale_and_keeps_the_last_level():
    term = heston.HestonTerm(0.04, 1.5, 0.9, -0.7, (0.03, 0.06), (0.5, 1.0))
    assert abs(term.cf(-1j, 1.3) - 1.0) < 1e-12
    longer = heston.HestonTerm(0.04, 1.5, 0.9, -0.7, (0.03, 0.06, 0.06), (0.5, 1.0, 2.0))
    assert abs(term.cf(1.7, 2.5) - longer.cf(1.7, 2.5)) < 1e-14


def test_local_variance_matches_dupire_in_prices():
    h = Heston(0.04, 1.5, 0.04, 0.6, -0.7)
    for T in (0.5, 2.0):
        sd = np.sqrt(h.cumulants(T)[1])
        k = np.linspace(-2.0 * sd, 2.0 * sd, 9)
        fd = localvol.price_local_variance(lambda k, T: h.price(1.0, np.exp(k), T), k, T)
        np.testing.assert_allclose(h.local_variance(k, T), fd, rtol=1e-3)


def test_local_variance_without_vol_of_vol_is_the_mean():
    h = Heston(0.03, 2.0, 0.06, 1e-5, -0.5)
    T = 0.7
    k = np.linspace(-0.3, 0.3, 7)
    mean = h.theta + (h.v0 - h.theta) * np.exp(-h.kappa * T)
    np.testing.assert_allclose(h.local_variance(k, T), mean, rtol=1e-4)


def test_local_variance_starts_at_spot_variance():
    h = Heston(0.04, 1.5, 0.04, 0.6, -0.7)
    assert h.local_variance(0.0, 1e-4) == pytest.approx(h.v0, rel=1e-3)
