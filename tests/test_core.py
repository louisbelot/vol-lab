import numpy as np
import pytest
from backends import needs_core
from scipy.special import ndtri

from vollab import core, mc, pde
from vollab import heston_mc as hm
from vollab.heston import Heston

pytestmark = needs_core

H = Heston(v0=0.04, kappa=0.5, theta=0.04, xi=1.0, rho=-0.9)


def test_ndtri_matches_scipy():
    tail = np.logspace(-300, -1, 600)
    p = np.r_[tail, np.linspace(0.01, 0.99, 999), 1.0 - tail[tail > 1e-15]]
    np.testing.assert_allclose(core.ndtri(p), ndtri(p), rtol=2e-15)
    assert core.ndtri(0.5) == 0.0
    assert core.ndtri([[0.0, 1.0]]).tolist() == [[-np.inf, np.inf]]


PDE_CASES = [
    dict(S=100.0, K=110.0, T=0.5, r=0.03, sigma=0.3, q=0.01),
    dict(S=50.0, K=50.0, T=5 / 12, r=0.1, sigma=0.4),
    dict(S=50.0, K=45.0, T=0.75, r=0.02, sigma=0.3, q=0.08),
]


@pytest.mark.parametrize("args", PDE_CASES)
@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("american", [False, True])
@pytest.mark.parametrize("grid", [(400, 200, 4), (151, 60, 0)])
def test_pde_matches_numpy(args, kind, american, grid):
    nx, nt, rannacher = grid
    kw = dict(**args, kind=kind, american=american, nx=nx, nt=nt, rannacher=rannacher)
    ref = pde.price(**kw)
    got = pde.price(**kw, backend="cpp")
    np.testing.assert_allclose(got, ref, rtol=1e-11, atol=1e-13)


def test_pde_errors_come_back_as_value_errors():
    with pytest.raises(ValueError, match="rannacher"):
        pde.price(100, 100, 1, 0.05, 0.2, rannacher=3, backend="cpp")
    with pytest.raises(ValueError, match="positive"):
        pde.price(100, 100, 0.0, 0.05, 0.2, backend="cpp")


def test_unknown_backend():
    with pytest.raises(ValueError, match="backend"):
        pde.price(100, 100, 1, 0.05, 0.2, backend="gpu")


def test_threads_do_not_change_the_paths():
    one = core.heston_qe(H, 100.0, 1.0, 8, 10_001, antithetic=True, seed=3, threads=1)
    many = core.heston_qe(H, 100.0, 1.0, 8, 10_001, antithetic=True, seed=3, threads=7)
    assert one[0].shape == (10_000,)
    np.testing.assert_array_equal(one[0], many[0])
    np.testing.assert_array_equal(one[1], many[1])


def test_seeds():
    a, _ = hm.terminal(H, 100.0, 1.0, 4, 1000, seed=5, backend="cpp")
    b, _ = hm.terminal(H, 100.0, 1.0, 4, 1000, seed=5, backend="cpp")
    c, _ = hm.terminal(H, 100.0, 1.0, 4, 1000, seed=np.random.default_rng(5), backend="cpp")
    d, _ = hm.terminal(H, 100.0, 1.0, 4, 1000, seed=6, backend="cpp")
    np.testing.assert_array_equal(a, b)
    assert not np.array_equal(a, c)
    assert not np.array_equal(a, d)


def test_euler_is_numpy_only():
    with pytest.raises(ValueError, match="QE"):
        hm.terminal(H, 100.0, 1.0, 4, 1000, scheme="euler", backend="cpp")


def test_asian_agrees_with_numpy():
    kw = dict(S=100.0, K=100.0, T=1.0, r=0.05, sigma=0.2, q=0.01, n_fix=52, n_paths=40_000)
    ref = mc.arithmetic_asian(**kw, control=True, seed=1)
    got = mc.arithmetic_asian(**kw, control=True, seed=1, backend="cpp")
    anti = mc.arithmetic_asian(**kw, antithetic=True, seed=1, backend="cpp")
    assert anti.n == 20_000
    assert abs(got.price - ref.price) < 4 * np.hypot(got.stderr, ref.stderr)
    assert abs(anti.price - ref.price) < 4 * np.hypot(anti.stderr, ref.stderr)
    assert got.stderr == pytest.approx(ref.stderr, rel=0.1)
