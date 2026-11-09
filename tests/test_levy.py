from dataclasses import astuple

import numpy as np
import pytest
import synthetic
from scipy.stats import poisson

from vollab import bs, calib, fourier, levy
from vollab.heston import Heston

F, T = 100.0, 0.5
K = np.array([60.0, 80.0, 95.0, 100.0, 105.0, 120.0, 150.0])
MERTON = levy.Merton(0.15, 0.8, -0.12, 0.18)
KOU = levy.Kou(0.12, 1.5, 0.35, 12.0, 6.0)
HESTON = Heston(0.04, 1.5, 0.05, 0.6, -0.7)

MODELS = [
    MERTON,
    KOU,
    levy.VarianceGamma(0.12, -0.14, 0.2),
    levy.CGMY(1.0, 5.0, 5.0, 0.5),
    levy.CGMY(0.3, 6.0, 9.0, 1.4, 0.1),
    levy.Bates(*astuple(HESTON), 0.5, -0.1, 0.15),
]


def merton_series(m, F, K, T, n_max=60):
    kbar = np.exp(m.mu + 0.5 * m.delta**2) - 1.0
    total = 0.0
    for n in range(n_max):
        Fn = F * np.exp(n * (m.mu + 0.5 * m.delta**2) - m.lam * kbar * T)
        sig = np.sqrt(m.sigma**2 + n * m.delta**2 / T)
        total = total + poisson.pmf(n, m.lam * T) * bs.price(Fn, K, T, 0.0, sig)
    return total


@pytest.mark.parametrize("m", MODELS, ids=lambda m: type(m).__name__)
def test_cf_is_a_martingale(m):
    assert m.cf(np.array(0.0), T) == pytest.approx(1.0, abs=1e-14)
    assert m.cf(np.array(-1j), T) == pytest.approx(1.0, abs=1e-12)


@pytest.mark.parametrize("m", MODELS, ids=lambda m: type(m).__name__)
def test_cos_matches_lewis(m):
    cf = lambda u: m.cf(u, T)  # noqa: E731
    np.testing.assert_allclose(m.price(F, K, T), fourier.lewis(cf, F, K), atol=1e-8)


@pytest.mark.parametrize("m", MODELS, ids=lambda m: type(m).__name__)
def test_put_call_parity(m):
    D = 0.97
    call, put = m.price(F, K, T, D), m.price(F, K, T, D, "put")
    np.testing.assert_allclose(call - put, D * (F - K), atol=1e-10)


def test_merton_matches_the_poisson_series():
    np.testing.assert_allclose(MERTON.price(F, K, T), merton_series(MERTON, F, K, T), atol=1e-10)


def test_merton_without_jumps_is_black_scholes():
    m = levy.Merton(0.2, 0.0, -0.1, 0.1)
    np.testing.assert_allclose(m.price(F, K, T), bs.price(F, K, T, 0.0, 0.2), atol=1e-11)


def test_merton_cumulants():
    c1, c2, c3, c4 = fourier.cumulants(lambda u: MERTON.cf(u, T))
    lam, mu, d = MERTON.lam, MERTON.mu, MERTON.delta
    assert c2 == pytest.approx(T * (MERTON.sigma**2 + lam * (mu**2 + d**2)), rel=1e-10)
    assert c3 == pytest.approx(T * lam * (mu**3 + 3 * mu * d**2), rel=1e-9)
    assert c4 == pytest.approx(T * lam * (mu**4 + 6 * mu**2 * d**2 + 3 * d**4), rel=1e-8)


def test_kou_cumulants():
    c2, c3 = fourier.cumulants(lambda u: KOU.cf(u, T))[1:3]
    p, e1, e2 = KOU.p, KOU.eta1, KOU.eta2
    m2 = 2 * (p / e1**2 + (1 - p) / e2**2)
    m3 = 6 * (p / e1**3 - (1 - p) / e2**3)
    assert c2 == pytest.approx(T * (KOU.sigma**2 + KOU.lam * m2), rel=1e-10)
    assert c3 == pytest.approx(T * KOU.lam * m3, rel=1e-9)


def test_kou_against_exact_simulation():
    rng = np.random.default_rng(7)
    n = 400_000
    jumps = rng.poisson(KOU.lam * T, n)
    total = np.zeros(n)
    for j in range(1, jumps.max() + 1):
        hit = jumps >= j
        up = rng.random(n) < KOU.p
        size = np.where(up, rng.exponential(1 / KOU.eta1, n), -rng.exponential(1 / KOU.eta2, n))
        total += np.where(hit, size, 0.0)
    drift = -T * KOU.exponent(np.array(-1j)).real
    x = drift + KOU.sigma * np.sqrt(T) * rng.standard_normal(n) + total
    payoff = np.maximum(F * np.exp(x)[:, None] - K, 0.0)
    mc, se = payoff.mean(0), payoff.std(0) / np.sqrt(n)
    assert np.all(np.abs(KOU.price(F, K, T) - mc) < 4 * se)


@pytest.mark.parametrize(
    "Y, want", [(0.5, 19.812948843), (1.5, 49.790905469), (1.98, 99.999905510)]
)
def test_cgmy_fang_oosterlee(Y, want):
    r = 0.1
    m = levy.CGMY(1.0, 5.0, 5.0, Y)
    got = m.price(100.0 * np.exp(r), 100.0, 1.0, np.exp(-r), L=10.0)[0]
    assert got == pytest.approx(want, abs=1e-8)


@pytest.mark.parametrize("T, want", [(0.1, 10.993703187), (1.0, 19.099354724)])
def test_variance_gamma_fang_oosterlee(T, want):
    r = 0.1
    m = levy.VarianceGamma(0.12, -0.14, 0.2)
    got = m.price(100.0 * np.exp(r * T), 90.0, T, np.exp(-r * T))[0]
    assert got == pytest.approx(want, abs=1e-8)


def test_bates_without_jumps_is_heston():
    b = levy.Bates(*astuple(HESTON), 0.0, -0.1, 0.1)
    np.testing.assert_allclose(b.price(F, K, T), HESTON.price(F, K, T), atol=1e-10)


def test_bates_with_frozen_variance_is_merton():
    b = levy.Bates(0.04, 1.0, 0.04, 1e-4, 0.0, 0.8, -0.12, 0.18)
    m = levy.Merton(0.2, 0.8, -0.12, 0.18)
    np.testing.assert_allclose(b.price(F, K, T), m.price(F, K, T), atol=1e-5)


def test_jumps_steepen_the_short_skew():
    def skew(m, T):
        v = calib.model_vols(m, F, F * np.exp([-0.02, 0.02]), T)
        return (v[1] - v[0]) / 0.04

    short, long = skew(MERTON, 0.05), skew(MERTON, 1.0)
    assert short < 2 * long < 0


def test_fit_recovers_merton():
    w = lambda k, t: calib.model_vols(MERTON, 100.0, 100.0 * np.exp(k), t) ** 2 * t  # noqa: E731
    smiles = synthetic.smiles(w, [0.05, 0.15, 0.4])
    got = calib.fit(
        lambda x: levy.Merton(*x),
        [0.2, 0.3, -0.05, 0.1],
        ([0.01, 0.0, -1.0, 0.01], [1.0, 10.0, 1.0, 1.0]),
        smiles,
    )
    np.testing.assert_allclose(
        [got.sigma, got.lam, got.mu, got.delta], [0.15, 0.8, -0.12, 0.18], atol=1e-5
    )


def test_jump_variance_is_the_log_contract_excess():
    m = levy.Merton(0.0, 0.8, -0.12, 0.18)
    c1 = fourier.cumulants(lambda u: m.cf(u, 0.5))[0]
    assert -2 * c1 / 0.5 == pytest.approx(levy.jump_variance(0.8, -0.12, 0.18), rel=1e-10)


def test_jumps_on_heston_is_bates():
    b = levy.Bates(*astuple(HESTON), 0.8, -0.12, 0.18)
    j = levy.Jumps(HESTON, 0.8, -0.12, 0.18)
    u = np.array([0.3, 2.0, 7.5])
    np.testing.assert_allclose(j.cf(u, 0.7), b.cf(u, 0.7), rtol=1e-13)
