import numpy as np
import pytest

from vollab import asian, bs, mc

ATM = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)
LINETSKY = [
    (2.0, 2.0, 1.0, 0.02, 0.10, 0.0559860415),
    (2.0, 2.0, 1.0, 0.18, 0.30, 0.2183875466),
    (2.0, 2.0, 2.0, 0.0125, 0.25, 0.1722687410),
    (1.9, 2.0, 1.0, 0.05, 0.50, 0.1931737903),
    (2.0, 2.0, 1.0, 0.05, 0.50, 0.2464156905),
    (2.1, 2.0, 1.0, 0.05, 0.50, 0.3062203648),
    (2.0, 2.0, 2.0, 0.05, 0.50, 0.3500952190),
]


def test_geometric_asian_single_fixing_is_black_scholes():
    for kind in ("call", "put"):
        expected = bs.price(**ATM, kind=kind)
        assert asian.geometric(**ATM, kind=kind, n_fix=1) == pytest.approx(expected, rel=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_geometric_asian_closed_form_vs_simulation(kind):
    S, K, T, r, sigma, q = 100.0, 95.0, 0.5, 0.03, 0.35, 0.01
    n_fix, n = 24, 400_000
    rng = np.random.default_rng(21)
    dt = T / n_fix
    steps = (r - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * rng.standard_normal((n, n_fix))
    G = S * np.exp(np.cumsum(steps, axis=1).mean(axis=1))
    w = 1.0 if kind == "call" else -1.0
    pay = np.exp(-r * T) * np.maximum(w * (G - K), 0.0)
    est, se = pay.mean(), pay.std(ddof=1) / np.sqrt(n)
    closed = asian.geometric(S, K, T, r, sigma, q, kind, n_fix)
    assert abs(est - closed) < 4 * se


@pytest.mark.parametrize("kind", ["call", "put"])
def test_continuous_geometric_is_the_dense_limit(kind):
    dense = asian.geometric(**ATM, kind=kind, n_fix=200_000)
    assert asian.geometric(**ATM, kind=kind) == pytest.approx(dense, rel=1e-5)


def test_moments_single_fixing():
    m1, m2 = asian.moments(100.0, 0.5, 0.04, 0.3, 0.01, n_fix=1)
    assert m1 == pytest.approx(100.0 * np.exp(0.03 * 0.5), rel=1e-14)
    assert m2 == pytest.approx(1e4 * np.exp((0.06 + 0.09) * 0.5), rel=1e-14)


def test_discrete_moments_vs_simulation():
    arith, _ = mc.gbm_averages(100.0, 1.0, 0.05, 0.01, 0.4, 12, 400_000, seed=8)
    m1, m2 = asian.moments(100.0, 1.0, 0.05, 0.4, 0.01, n_fix=12)
    a = arith.ravel()
    se1 = a.std(ddof=1) / np.sqrt(a.size)
    se2 = (a**2).std(ddof=1) / np.sqrt(a.size)
    assert abs(a.mean() - m1) < 4 * se1
    assert abs((a**2).mean() - m2) < 4 * se2


@pytest.mark.parametrize("r,q,sigma", [(0.05, 0.01, 0.2), (0.0, 0.0, 0.3), (0.01, 0.1, 0.3)])
def test_continuous_moments_are_the_dense_limit(r, q, sigma):
    m1, m2 = asian.moments(100.0, 2.0, r, sigma, q)
    d1, d2 = asian.moments(100.0, 2.0, r, sigma, q, n_fix=100_000)
    assert m1 == pytest.approx(d1, rel=1e-4)
    assert m2 == pytest.approx(d2, rel=1e-4)


@pytest.mark.parametrize("S,K,T,r,sigma,expected", LINETSKY)
def test_lognormal_overprices_by_under_three_percent(S, K, T, r, sigma, expected):
    err = asian.lognormal(S, K, T, r, sigma) - expected
    assert 0.0 < err < 0.03 * expected
