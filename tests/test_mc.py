import numpy as np
import pytest
from backends import BACKENDS

from vollab import bs, mc

ATM = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01)


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("antithetic", [False, True])
@pytest.mark.parametrize("control", [False, True])
def test_european_within_four_stderr(kind, antithetic, control):
    res = mc.european(
        **ATM, kind=kind, n_paths=200_000, antithetic=antithetic, control=control, seed=11
    )
    assert abs(res.price - bs.price(**ATM, kind=kind)) < 4 * res.stderr


def test_variance_reduction_on_european_call():
    kw = dict(**ATM, kind="call", n_paths=100_000, seed=3)
    plain = mc.european(**kw)
    anti = mc.european(**kw, antithetic=True)
    cv = mc.european(**kw, control=True)
    assert anti.n == 50_000
    assert anti.stderr < 0.8 * plain.stderr
    assert cv.stderr < 0.5 * plain.stderr


@pytest.mark.parametrize("antithetic", [False, True])
def test_reported_stderr_matches_spread_of_estimates(antithetic):
    rng = np.random.default_rng(5)
    runs = [mc.european(**ATM, n_paths=2_000, antithetic=antithetic, seed=rng) for _ in range(400)]
    spread = np.std([r.price for r in runs], ddof=1)
    reported = np.mean([r.stderr for r in runs])
    assert 0.85 < spread / reported < 1.15


def test_seed_reproducible():
    a = mc.arithmetic_asian(**ATM, n_fix=12, n_paths=1_000, seed=9)
    b = mc.arithmetic_asian(**ATM, n_fix=12, n_paths=1_000, seed=9)
    assert a == b


def test_geometric_asian_single_fixing_is_black_scholes():
    for kind in ("call", "put"):
        expected = bs.price(**ATM, kind=kind)
        assert mc.geometric_asian(**ATM, kind=kind, n_fix=1) == pytest.approx(expected, rel=1e-12)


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
    closed = mc.geometric_asian(S, K, T, r, sigma, q, kind, n_fix)
    assert abs(est - closed) < 4 * se


@pytest.mark.parametrize("backend", BACKENDS)
def test_arithmetic_asian_single_fixing_is_european(backend):
    res = mc.arithmetic_asian(**ATM, n_fix=1, n_paths=200_000, seed=4, backend=backend)
    assert abs(res.price - bs.price(**ATM)) < 4 * res.stderr


@pytest.mark.parametrize("backend", BACKENDS)
def test_kemna_vorst_control(backend):
    kw = dict(**ATM, kind="call", n_fix=52, n_paths=40_000, backend=backend)
    plain = mc.arithmetic_asian(**kw, antithetic=True, seed=1)
    cv = mc.arithmetic_asian(**kw, control=True, seed=2)
    assert cv.stderr < plain.stderr / 20
    assert abs(cv.price - plain.price) < 4 * np.hypot(cv.stderr, plain.stderr)
    assert cv.price > mc.geometric_asian(**ATM, kind="call", n_fix=52)
