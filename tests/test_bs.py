import numpy as np
import pytest
from scipy.integrate import quad

from vollab import bs

GRID = dict(
    S=np.array([[60.0], [95.0], [100.0], [130.0]]),
    K=100.0,
    T=np.array([0.05, 0.5, 2.0]),
    r=0.03,
    sigma=0.25,
    q=0.01,
)


def test_hull_example():
    # Hull, Options Futures and Other Derivatives, Example 15.6: c = 4.76, p = 0.81
    c = bs.price(42, 40, 0.5, 0.1, 0.2, kind="call")
    p = bs.price(42, 40, 0.5, 0.1, 0.2, kind="put")
    assert c == pytest.approx(4.76, abs=5e-3)
    assert p == pytest.approx(0.81, abs=5e-3)


def test_put_call_parity():
    c = bs.price(**GRID, kind="call")
    p = bs.price(**GRID, kind="put")
    S, K, T, r, q = GRID["S"], GRID["K"], GRID["T"], GRID["r"], GRID["q"]
    np.testing.assert_allclose(c - p, S * np.exp(-q * T) - K * np.exp(-r * T), atol=1e-12)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_price_matches_lognormal_integral(kind):
    S, K, T, r, sigma, q = 100.0, 110.0, 0.75, 0.04, 0.3, 0.02
    m = np.log(S) + (r - q - 0.5 * sigma**2) * T
    s = sigma * np.sqrt(T)
    payoff = (lambda x: max(x - K, 0.0)) if kind == "call" else (lambda x: max(K - x, 0.0))

    def integrand(z):
        return payoff(np.exp(m + s * z)) * bs.norm_pdf(z)

    split = (np.log(K) - m) / s
    expected = np.exp(-r * T) * (quad(integrand, -12, split)[0] + quad(integrand, split, 12)[0])
    assert bs.price(S, K, T, r, sigma, q, kind) == pytest.approx(expected, rel=1e-10)


def test_bounds():
    c = bs.price(**GRID, kind="call")
    p = bs.price(**GRID, kind="put")
    S, K, T, r, q = GRID["S"], GRID["K"], GRID["T"], GRID["r"], GRID["q"]
    fwd_intrinsic = S * np.exp(-q * T) - K * np.exp(-r * T)
    assert np.all(c >= np.maximum(fwd_intrinsic, 0.0))
    assert np.all(c <= S * np.exp(-q * T))
    assert np.all(p >= np.maximum(-fwd_intrinsic, 0.0))
    assert np.all(p <= K * np.exp(-r * T))


def _fd(f, kw, name, h):
    up = f(**dict(kw, **{name: kw[name] + h}))
    dn = f(**dict(kw, **{name: kw[name] - h}))
    return (up - dn) / (2 * h)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_greeks_match_finite_differences(kind):
    kw = dict(S=97.0, K=100.0, T=0.6, r=0.03, sigma=0.22, q=0.015)
    g = bs.greeks(**kw, kind=kind)

    def px(**a):
        return bs.price(**a, kind=kind)

    def delta(**a):
        return bs.greeks(**a, kind=kind).delta

    def vega(**a):
        return bs.greeks(**a, kind=kind).vega

    assert g.delta == pytest.approx(_fd(px, kw, "S", 1e-4), rel=1e-7)
    assert g.vega == pytest.approx(_fd(px, kw, "sigma", 1e-6), rel=1e-7)
    assert g.rho == pytest.approx(_fd(px, kw, "r", 1e-6), rel=1e-7)
    # theta is dV/dt, and time to expiry shrinks as t grows
    assert g.theta == pytest.approx(-_fd(px, kw, "T", 1e-6), rel=1e-6)
    assert g.gamma == pytest.approx(_fd(delta, kw, "S", 1e-4), rel=1e-7)
    assert g.vanna == pytest.approx(_fd(vega, kw, "S", 1e-4), rel=1e-6)
    assert g.volga == pytest.approx(_fd(vega, kw, "sigma", 1e-6), rel=1e-6)


def test_gamma_and_vega_same_for_call_and_put():
    c = bs.greeks(**GRID, kind="call")
    p = bs.greeks(**GRID, kind="put")
    np.testing.assert_allclose(c.gamma, p.gamma)
    np.testing.assert_allclose(c.vega, p.vega)
    S, T, q = GRID["S"], GRID["T"], GRID["q"]
    np.testing.assert_allclose(c.delta - p.delta, np.exp(-q * T) * np.ones_like(S), atol=1e-15)


def test_rejects_bad_kind():
    with pytest.raises(ValueError):
        bs.price(100, 100, 1, 0, 0.2, kind="straddle")
