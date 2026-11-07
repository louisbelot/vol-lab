import numpy as np
import pytest
from backends import BACKENDS

from vollab import asian, bs, mc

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
    assert cv.price > asian.geometric(**ATM, kind="call", n_fix=52)
